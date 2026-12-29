use super::*;
use crate::commitment::{
    compile_commitment_request, BackendKindId, CommitmentRequestCapabilities, CommitmentSource,
    DenseType, OneHotIndexWidth, OneHotType, PolynomialType, ShortNormType,
};
use crate::opaque::RecursiveWitnessFlat;
use crate::opaque::{CommitInnerPlan, ComputeBackendSetup};
use crate::{AkitaProverSetup, DensePoly, OneHotPoly};
use akita_error::AkitaError;
use akita_params::SetupMatrixCapacity;
use jolt_field::{CanonicalEncoding, Prime128Offset275, Ring, Zero};

type F = Prime128Offset275;
const D: usize = 64;

struct CpuTestBackend;

fn plan() -> CommitInnerPlan {
    CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: 1,
        n_a: 2,
        num_positions_per_block: 8,
        num_digits_inner: 1,
        log_basis_inner: 1,
    }
}

fn prepared() -> (AkitaProverSetup<F>, CpuPreparedSetup<F>) {
    let plan = plan();
    let setup = AkitaProverSetup::generate_with_capacity(
        9,
        1,
        SetupMatrixCapacity {
            num_field_elements: plan.n_a * plan.num_positions_per_block * D,
        },
    )
    .unwrap();
    let prepared = CpuBackend::<F, F>::for_arithmetic_tests()
        .prepare_setup(&setup)
        .unwrap();
    (setup, prepared)
}

fn capabilities(types: Vec<PolynomialType>) -> CommitmentRequestCapabilities {
    CommitmentRequestCapabilities::split::<()>(
        BackendKindId::of::<CpuTestBackend>("cpu-test").unwrap(),
        types,
    )
}

#[test]
fn resolved_homogeneous_groups_cover_dense_and_all_onehot_widths() {
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let dense = DensePoly::from_field_evals(
        9,
        (0usize..512)
            .map(|index| F::from_u64(u64::from(index.is_multiple_of(5))))
            .collect::<Vec<_>>(),
    )
    .unwrap();

    macro_rules! onehot {
        ($index:ty) => {
            OneHotPoly::<F, $index>::new(
                64,
                (0usize..8)
                    .map(|chunk| {
                        (!chunk.is_multiple_of(3)).then_some(((chunk * 11) % 64) as $index)
                    })
                    .collect(),
            )
            .unwrap()
        };
    }
    let u8_poly = onehot!(u8);
    let u16_poly = onehot!(u16);
    let u32_poly = onehot!(u32);
    let usize_poly = onehot!(usize);
    macro_rules! assert_group {
        ($poly:expr, $kind:expr) => {{
            let source_refs: [&dyn CommitmentSource<F>; 1] = [$poly];
            let resolved =
                compile_commitment_request(&plan(), &source_refs, &capabilities(vec![$kind]))
                    .unwrap()
                    .materialize(None)
                    .unwrap();
            let actual = backend
                .commit_resolved_inner_host::<D>(&prepared, &resolved, plan(), false)
                .unwrap();
            assert_eq!(actual.len(), 1);
            assert_eq!(actual[0].ring_dim(), D);
            assert_eq!(actual[0].count(), plan().n_a);
        }};
    }

    assert_group!(&dense, PolynomialType::Dense(DenseType::Coefficients));
    assert_group!(
        &u8_poly,
        PolynomialType::OneHot(OneHotType::new(64, OneHotIndexWidth::U8).unwrap())
    );
    assert_group!(
        &u16_poly,
        PolynomialType::OneHot(OneHotType::new(64, OneHotIndexWidth::U16).unwrap())
    );
    assert_group!(
        &u32_poly,
        PolynomialType::OneHot(OneHotType::new(64, OneHotIndexWidth::U32).unwrap())
    );
    assert_group!(
        &usize_poly,
        PolynomialType::OneHot(OneHotType::new(64, OneHotIndexWidth::Usize).unwrap())
    );
}

#[test]
fn resolved_packed_short_norm_commits_without_full_decode() {
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let witness = RecursiveWitnessFlat::from_i8_digits(
        (0usize..512)
            .map(|index| match index % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect(),
    );
    let source_refs: [&dyn CommitmentSource<F>; 1] = [&witness];
    let resolved = compile_commitment_request(
        &plan(),
        &source_refs,
        &capabilities(vec![PolynomialType::ShortNorm(
            ShortNormType::new(2).unwrap(),
        )]),
    )
    .unwrap()
    .materialize(None)
    .unwrap();
    let actual = backend
        .commit_resolved_inner_host::<D>(&prepared, &resolved, plan(), false)
        .unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].ring_dim(), D);
    assert_eq!(actual[0].count(), plan().n_a);
}

#[test]
fn resolved_sources_reject_a_different_execution_plan() {
    let (_setup, prepared) = prepared();
    let dense = DensePoly::from_field_evals(9, vec![F::from_u64(0); 512]).unwrap();
    let source_refs: [&dyn CommitmentSource<F>; 1] = [&dense];
    let resolved = compile_commitment_request(
        &plan(),
        &source_refs,
        &capabilities(vec![PolynomialType::Dense(DenseType::Coefficients)]),
    )
    .unwrap()
    .materialize(None)
    .unwrap();
    let mut other_plan = plan();
    other_plan.n_a = 1;

    assert!(CpuBackend::<F, F>::for_arithmetic_tests()
        .commit_resolved_inner_host::<D>(&prepared, &resolved, other_plan, false)
        .is_err());
}

struct SignedCommitSource<'a>(crate::commitment::SignedBlocks<'a>);

impl CommitmentSource<F> for SignedCommitSource<'_> {
    fn descriptor(&self) -> Result<crate::commitment::CommitSourceDescriptor, AkitaError> {
        let len = 1 << self.0.num_vars();
        crate::commitment::CommitSourceDescriptor::new(
            self.0.num_vars(),
            len,
            len,
            crate::commitment::CommitSourceClass::Dense,
            "signed-test",
        )
    }

    fn committed_centered_reach(&self, _: u128, _: u128) -> Result<(u128, u128), AkitaError> {
        Ok((32768, 32767))
    }

    fn available_polynomial_types(
        &self,
        _: &CommitInnerPlan,
    ) -> Result<crate::commitment::AvailablePolynomialTypes, AkitaError> {
        Ok(crate::commitment::AvailablePolynomialTypes::signed_blocks())
    }

    fn represent_as(
        &self,
        _: crate::commitment::PolynomialTypeSelection,
        _: &CommitInnerPlan,
    ) -> Result<crate::commitment::PolynomialRepresentation<'_, F>, AkitaError> {
        Ok(crate::commitment::PolynomialRepresentation::signed_blocks(
            self.0,
        ))
    }
}

struct SignedTestDecoder<'a>(&'a [i8]);
impl crate::commitment::SignedBlockDecoder for SignedTestDecoder<'_> {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        out.copy_from_slice(&self.0[start..start + out.len()]);
    }
}

#[test]
fn signed_block_commit_matches_field_full_and_short_all_storage() {
    use crate::commitment::{AcceptedReach, SignedBlocks};
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let accepted = Some(AcceptedReach {
        modulus: (-F::from_u64(1)).to_u128_checked().unwrap() + 1,
        centering_threshold: akita_params::field_modulus::<F>().unwrap() / 2,
        negative_abs: None,
        positive: None,
    });
    for (num_digits, log_basis) in [(1, 3), (2, 3), (1, 9), (2, 9)] {
        let plan = CommitInnerPlan {
            num_digits_inner: num_digits,
            log_basis_inner: log_basis,
            num_positions_per_block: 4,
            num_live_blocks: 2,
            ..plan()
        };
        for len in [512, 509] {
            let values: Vec<i8> = (0..len).map(|i| (i % 7) as i8 - 3).collect();
            let wide: Vec<i16> = values
                .iter()
                .map(|&v| i16::from(v) * if log_basis >= 9 { 63 } else { 1 })
                .collect();
            let decoder = SignedTestDecoder(&values);
            let mut field_values = vec![F::zero(); 512];
            for (dst, &v) in field_values.iter_mut().zip(&values) {
                *dst = F::from_i8(v);
            }
            let dense = DensePoly::from_field_evals(9, field_values).unwrap();
            let dense_refs: [&dyn CommitmentSource<F>; 1] = [&dense];
            let expected = backend
                .commit_resolved_inner_host::<D>(
                    &prepared,
                    &compile_commitment_request(
                        &plan,
                        &dense_refs,
                        &capabilities(vec![PolynomialType::Dense(DenseType::Coefficients)]),
                    )
                    .unwrap()
                    .materialize(None)
                    .unwrap(),
                    plan,
                    false,
                )
                .unwrap();
            let mut wide_fields = vec![F::zero(); 512];
            for (dst, &v) in wide_fields.iter_mut().zip(&wide) {
                *dst = F::from_i16(v);
            }
            let wide_dense = DensePoly::from_field_evals(9, wide_fields).unwrap();
            let wide_refs: [&dyn CommitmentSource<F>; 1] = [&wide_dense];
            let wide_expected = backend
                .commit_resolved_inner_host::<D>(
                    &prepared,
                    &compile_commitment_request(
                        &plan,
                        &wide_refs,
                        &capabilities(vec![PolynomialType::Dense(DenseType::Coefficients)]),
                    )
                    .unwrap()
                    .materialize(None)
                    .unwrap(),
                    plan,
                    false,
                )
                .unwrap();
            for (blocks, expected) in [
                (SignedBlocks::i8(&values, 9).unwrap(), &expected),
                (SignedBlocks::i16(&wide, 9).unwrap(), &wide_expected),
                (
                    SignedBlocks::decoded_i8(&decoder, len, 9).unwrap(),
                    &expected,
                ),
            ] {
                let source = SignedCommitSource(blocks);
                let refs: [&dyn CommitmentSource<F>; 1] = [&source];
                let resolved = compile_commitment_request(
                    &plan,
                    &refs,
                    &capabilities(vec![PolynomialType::Dense(DenseType::SignedBlocks)]),
                )
                .unwrap()
                .materialize(accepted)
                .unwrap();
                for secret in [false, true] {
                    let actual = backend
                        .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, secret)
                        .unwrap();
                    assert_eq!(actual.is_secret(), secret);
                    assert_eq!(
                        &actual, expected,
                        "digits={num_digits}, basis={log_basis}, len={len}, secret={secret}"
                    );
                }
            }
        }
    }
}

#[test]
fn signed_block_dispatch_requires_accepted_reach_and_rejects_outside_bound() {
    use crate::commitment::{AcceptedReach, SignedBlocks};
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let plan = CommitInnerPlan {
        log_basis_inner: 3,
        ..plan()
    };
    let values = vec![2i8; 512];
    let wide = vec![2i16; 512];
    let decoder = SignedTestDecoder(&values);
    for blocks in [
        SignedBlocks::i8(&values, 9).unwrap(),
        SignedBlocks::i16(&wide, 9).unwrap(),
        SignedBlocks::decoded_i8(&decoder, 512, 9).unwrap(),
    ] {
        let source = SignedCommitSource(blocks);
        let refs: [&dyn CommitmentSource<F>; 1] = [&source];
        for accepted in [
            None,
            Some(AcceptedReach {
                modulus: (-F::from_u64(1)).to_u128_checked().unwrap() + 1,
                centering_threshold: akita_params::field_modulus::<F>().unwrap() / 2,
                negative_abs: Some(1),
                positive: Some(1),
            }),
        ] {
            let resolved = compile_commitment_request(
                &plan,
                &refs,
                &capabilities(vec![PolynomialType::Dense(DenseType::SignedBlocks)]),
            )
            .unwrap()
            .materialize(accepted)
            .unwrap();
            let error = backend
                .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, false)
                .unwrap_err();
            assert!(matches!(error, AkitaError::InvalidInput(_)));
        }
    }
}

#[test]
fn signed_block_full_width_base_two_commit_matches_dense() {
    use crate::commitment::{AcceptedReach, SignedBlocks};
    let modulus = (-F::from_u64(1)).to_u128_checked().unwrap() + 1;
    let num_digits = (128 - (modulus - 1).leading_zeros()) as usize;
    let plan = CommitInnerPlan {
        num_digits_inner: num_digits,
        ..plan()
    };
    let setup = AkitaProverSetup::generate_with_capacity(
        9,
        1,
        SetupMatrixCapacity {
            num_field_elements: plan.n_a * 8 * D * num_digits,
        },
    )
    .unwrap();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let prepared = backend.prepare_setup(&setup).unwrap();
    let values = vec![1i8; 512];
    let wide = vec![1i16; 512];
    let decoder = SignedTestDecoder(&values);
    let dense = DensePoly::from_field_evals(9, vec![F::from_u64(1); 512]).unwrap();
    let bounds = AcceptedReach {
        modulus,
        centering_threshold: 0,
        negative_abs: Some(modulus - 1),
        positive: Some(0),
    };
    assert_eq!(
        dense.committed_centered_reach(modulus, 0).unwrap(),
        (modulus - 1, 0)
    );
    let refs: [&dyn CommitmentSource<F>; 1] = [&dense];
    let request = compile_commitment_request(
        &plan,
        &refs,
        &capabilities(vec![PolynomialType::Dense(DenseType::Coefficients)]),
    )
    .unwrap()
    .materialize(Some(bounds))
    .unwrap();
    let expected = backend
        .commit_resolved_inner_host::<D>(&prepared, &request, plan, false)
        .unwrap();
    for blocks in [
        SignedBlocks::i8(&values, 9).unwrap(),
        SignedBlocks::i16(&wide, 9).unwrap(),
        SignedBlocks::decoded_i8(&decoder, 512, 9).unwrap(),
    ] {
        let source = SignedCommitSource(blocks);
        let refs: [&dyn CommitmentSource<F>; 1] = [&source];
        let request = compile_commitment_request(
            &plan,
            &refs,
            &capabilities(vec![PolynomialType::Dense(DenseType::SignedBlocks)]),
        )
        .unwrap()
        .materialize(Some(bounds))
        .unwrap();
        assert_eq!(
            backend
                .commit_resolved_inner_host::<D>(&prepared, &request, plan, false)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn signed_i32_commit_and_open_match_dense() {
    const CAP: i32 = (1 << 30) - 1;
    check_signed_i32_commit_and_open(
        &[-CAP, -CAP + 1, -32769, -1, 0, 1, 32768, CAP - 1, CAP],
        4,
        1 << 30,
        CAP as u128,
    );
}

#[test]
fn signed_i32_full_range_commit_and_open_match_dense() {
    const CAP: i32 = (1 << 30) - 1;
    check_signed_i32_commit_and_open(
        &[
            i32::MIN,
            -CAP,
            -CAP + 1,
            -32769,
            -1,
            0,
            1,
            32768,
            CAP - 1,
            CAP,
            i32::MAX,
        ],
        5,
        1 << 31,
        i32::MAX as u128,
    );
}

fn check_signed_i32_commit_and_open(
    coefficients: &[i32],
    num_digits_inner: usize,
    negative_abs: u128,
    positive: u128,
) {
    use crate::commitment::{AcceptedReach, SignedBlocks};
    use crate::opaque::{DecomposeFoldPlan, OpeningFoldKernel, RootOpeningSource};
    use crate::sources::signed_blocks::SignedBlockPoly;
    use akita_algebra::ring::cyclotomic::decompose_centering_threshold;
    use akita_challenges::SparseChallenge;

    const VARS: usize = 9;
    let plan = CommitInnerPlan {
        num_digits_inner,
        log_basis_inner: 8,
        ..plan()
    };
    let modulus = akita_params::field_modulus::<F>().unwrap();
    let accepted = AcceptedReach {
        modulus,
        centering_threshold: decompose_centering_threshold(
            plan.num_digits_inner,
            plan.log_basis_inner,
            modulus,
        ),
        negative_abs: Some(negative_abs),
        positive: Some(positive),
    };
    let setup = AkitaProverSetup::generate_with_capacity(
        VARS,
        1,
        SetupMatrixCapacity {
            num_field_elements: plan.n_a * plan.num_positions_per_block * D * plan.num_digits_inner,
        },
    )
    .unwrap();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let prepared = backend.prepare_setup(&setup).unwrap();

    let values: Vec<_> = coefficients
        .iter()
        .copied()
        .cycle()
        .take((1 << VARS) - 7)
        .collect();
    let mut fields: Vec<_> = values.iter().copied().map(F::from_i32).collect();
    fields.resize(1 << VARS, F::zero());
    let dense = DensePoly::from_field_evals(VARS, fields).unwrap();
    let commit = |poly: &dyn CommitmentSource<F>, repr| {
        let sources = [poly];
        let resolved = compile_commitment_request(
            &plan,
            &sources,
            &capabilities(vec![PolynomialType::Dense(repr)]),
        )
        .unwrap()
        .materialize(Some(accepted))
        .unwrap();
        backend
            .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, false)
            .unwrap()
    };
    let expected = commit(&dense, DenseType::Coefficients);
    let borrowed = SignedBlocks::i32(&values, VARS).unwrap();
    assert_eq!(
        commit(&SignedCommitSource(borrowed), DenseType::SignedBlocks),
        expected
    );
    let signed = SignedBlockPoly::i32(values, VARS).unwrap();
    assert_eq!(commit(&signed, DenseType::SignedBlocks), expected);

    let challenges = [SparseChallenge {
        positions: vec![0, 7].into(),
        coeffs: vec![1, -1].into(),
    }];
    let fold = DecomposeFoldPlan {
        challenges: &challenges,
        num_positions_per_block: plan.num_positions_per_block,
        num_digits: plan.num_digits_inner,
        log_basis: plan.log_basis_inner,
    };
    let dense_view = <DensePoly<F> as RootOpeningSource<F, D>>::opening_view(&dense).unwrap();
    let signed_view = <SignedBlockPoly as RootOpeningSource<F, D>>::opening_view(&signed).unwrap();
    let expected = <CpuBackend<F, F> as OpeningFoldKernel<_, F, D>>::decompose_fold(
        &backend, None, dense_view, fold,
    )
    .unwrap();
    let actual = <CpuBackend<F, F> as OpeningFoldKernel<_, F, D>>::decompose_fold(
        &backend,
        None,
        signed_view,
        fold,
    )
    .unwrap();
    assert_eq!(
        actual.centered_coeffs_flat(),
        expected.centered_coeffs_flat()
    );
}

#[test]
fn secret_commits_take_the_constant_time_route_even_where_ifma52_is_preferred() {
    use super::commitment::{commit_route, CommitRoute};
    use crate::kernels::linear::I8CommitPolicy;
    use akita_params::SignedDigitKernel;

    let secret = I8CommitPolicy::ConstantTime;
    let never =
        || -> Result<bool, AkitaError> { panic!("secret digits consulted the IFMA52 choice") };
    assert_eq!(
        commit_route(secret, SignedDigitKernel::I8, never).unwrap(),
        CommitRoute::I8
    );
    assert_eq!(
        commit_route(secret, SignedDigitKernel::I16, never).unwrap(),
        CommitRoute::SecretPlanes
    );
    let preferred = || Ok(true);
    assert_eq!(
        commit_route(I8CommitPolicy::Dense, SignedDigitKernel::I8, preferred).unwrap(),
        CommitRoute::ExactI16
    );
    assert_eq!(
        commit_route(I8CommitPolicy::Dense, SignedDigitKernel::I16, never).unwrap(),
        CommitRoute::ExactI16
    );

    // Secret rows match the clear exact-i16 and i8 routes and stay guarded,
    // including digits at both ends of each alphabet. The 16-bit digit
    // 32767 carries into a third radix-256 plane.
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    for log_basis in [3, 8, 9, 15, 16] {
        let plan = CommitInnerPlan {
            num_digits_inner: 2,
            log_basis_inner: log_basis,
            num_positions_per_block: 4,
            num_live_blocks: 2,
            ..plan()
        };
        let half = 1i64 << (log_basis - 1);
        let digits: Vec<i64> = [
            -half,
            -half + 1,
            -129,
            -128,
            -1,
            0,
            1,
            127,
            128,
            255,
            256,
            half - 1,
        ]
        .into_iter()
        .filter(|digit| (-half..half).contains(digit))
        .collect();
        let fields: Vec<F> = (0..512)
            .map(|index| {
                let low = digits[index % digits.len()];
                let high = digits[index / digits.len() % digits.len()];
                F::from_i64(low + (high << log_basis))
            })
            .collect();
        let dense = DensePoly::from_field_evals(9, fields).unwrap();
        let sources: [&dyn CommitmentSource<F>; 1] = [&dense];
        let resolved = compile_commitment_request(
            &plan,
            &sources,
            &capabilities(vec![PolynomialType::Dense(DenseType::Coefficients)]),
        )
        .unwrap()
        .materialize(None)
        .unwrap();
        let commit = |secret| {
            backend
                .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, secret)
                .unwrap()
        };
        let clear = commit(false);
        let private = commit(true);
        assert!(!clear.is_secret());
        assert!(private.is_secret());
        assert_eq!(private, clear, "basis={log_basis}");
    }
}

#[test]
fn private_successor_without_fresh_masks_wipes_original_blocks() {
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let plan = CommitInnerPlan {
        log_basis_inner: 3,
        ..plan()
    };
    let commit = |secret: bool| {
        let witness = RecursiveWitnessFlat::from_tensor_packed_i8_digits_with_secrecy(
            &[1; 512],
            512,
            secret.then_some(2),
        )
        .unwrap();
        let sources: [&dyn CommitmentSource<F>; 1] = [&witness];
        let resolved = compile_commitment_request(
            &plan,
            &sources,
            &capabilities(vec![PolynomialType::ShortNorm(
                ShortNormType::new_with_secrecy(2, secret).unwrap(),
            )]),
        )
        .unwrap()
        .materialize(None)
        .unwrap();
        backend
            .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, false)
            .unwrap()
    };
    crate::WIPED_INNER_BLOCKS.set(0);
    let clear = commit(false);
    assert!(!clear.is_secret());
    assert_eq!(crate::WIPED_INNER_BLOCKS.get(), 0);
    let private = commit(true);
    assert!(private.is_secret());
    assert_eq!(private, clear);
    assert_eq!(crate::WIPED_INNER_BLOCKS.get(), 1);
}

#[test]
fn private_decoded_group_rejects_second_source_after_nonzero_first_image() {
    use crate::commitment::{AcceptedReach, SignedBlocks};
    let (_setup, prepared) = prepared();
    let backend = CpuBackend::<F, F>::for_arithmetic_tests();
    let modulus = akita_params::field_modulus::<F>().unwrap();
    let accepted = AcceptedReach {
        modulus,
        centering_threshold: modulus / 2,
        negative_abs: Some(1),
        positive: Some(1),
    };
    let first = SignedTestDecoder(&[1; 1024]);
    let mut bad = [1; 1024];
    bad[1023] = 2;
    let second = SignedTestDecoder(&bad);
    let first = SignedCommitSource(SignedBlocks::decoded_i8(&first, 1024, 10).unwrap());
    let second = SignedCommitSource(SignedBlocks::decoded_i8(&second, 1024, 10).unwrap());
    let sources: [&dyn CommitmentSource<F>; 2] = [&first, &second];
    for log_basis_inner in [3, 9] {
        let plan = CommitInnerPlan {
            num_positions_per_block: 1,
            num_live_blocks: 16,
            log_basis_inner,
            ..plan()
        };
        let resolved = compile_commitment_request(
            &plan,
            &sources,
            &capabilities(vec![PolynomialType::Dense(DenseType::SignedBlocks)]),
        )
        .unwrap()
        .materialize(Some(accepted))
        .unwrap();
        crate::WIPED_INNER_BLOCKS.set(0);
        let error = backend
            .commit_resolved_inner_host::<D>(&prepared, &resolved, plan, true)
            .unwrap_err();
        assert!(matches!(error, AkitaError::InvalidInput(message)
            if message == "committed source exceeds the scheduled coefficient bound"));
        // The first image was complete. Parallel workers may finish a
        // varying number of blocks of the second before the last one fails.
        assert!(crate::WIPED_INNER_BLOCKS.get() >= plan.num_live_blocks);
    }
}
