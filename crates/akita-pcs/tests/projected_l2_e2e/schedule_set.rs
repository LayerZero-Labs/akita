//! The projected-L2 schedule set end to end: the fp128 dense `2^26`, fp128
//! one-hot `2^30` and fp64 dense `2^26` rows each prove from their checked-in
//! artifact, match their byte model, verify, refuse a wrong claim and keep
//! their bytes.

use super::*;
use akita_config::proof_optimized::projected_l2::{
    Fp128DenseProjectedL2, Fp128OneHotProjectedL2, Fp64DenseProjectedL2,
};

/// The golden line of the fp128 dense row.
const GOLDEN_FP128_DENSE: &str = "fp128_dense_projected_l2 final=26:1 commitments=2dfbb9e056f5079cbaabf2dbfe353c0ce75e6e7c5ca7c551d92f66077926aec4 proof_len=58927 proof=dfa51d626c3472669412c1fcf0d9cb00244b2ebd5072c11dc7dff8d830e5b428";

/// The golden line of the fp128 one-hot row.
const GOLDEN_FP128_ONE_HOT: &str = "fp128_onehot_projected_l2 final=30:1 commitments=dbfc3b046f5f542f2366ae6b17c82ab992f07c63d147b813d8a6dbd097eae4a7 proof_len=57738 proof=5029ba6725a8fe99fdba70a05005f80fa498b828e4effeb887a17bd408ac6f3d";

/// The golden line of the fp64 dense row.
const GOLDEN_FP64_DENSE: &str = "fp64_dense_projected_l2 final=26:1 commitments=8b103797a863b1260025cd3b3fe21962ede933f23a549d243e9a9b00982f18b2 proof_len=60062 proof=a009c81beffa8000abd49571995cd7f33dbe95a458f7b34a8b07fcbebfbdfb13";

/// `Cfg`'s checked-in catalog in the projected-L2 schedule set.
pub(super) fn set_catalog<Cfg: CommitmentConfig>() -> TrustedScheduleCatalog<Cfg> {
    akita_config::test_support::workspace_set_schedule_catalog::<Cfg>(
        akita_params::PROJECTED_L2_SCHEDULE_ARTIFACT_SET,
        CHUNKING,
    )
    .unwrap()
}

/// Commits one dense polynomial of `$num_vars` variables under `$cfg`'s
/// checked-in row, proves one opening at its byte model, checks that the
/// verifier accepts it and refuses a wrong claim, and returns the row's
/// golden line, labelled `$label`. A macro, as the fields differ by config.
macro_rules! dense_row_golden_line {
    ($cfg:ty, $num_vars:expr, $label:expr) => {{
        type Cfg = $cfg;
        type F = <Cfg as CommitmentConfig>::Field;
        type E = <Cfg as CommitmentConfig>::ExtField;
        let num_vars: usize = $num_vars;
        let scheme = AkitaCommitmentScheme::<Cfg>::new(set_catalog::<Cfg>());
        let setup = scheme.setup_prover(num_vars, 1).unwrap();
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).unwrap();
        let mut state = 0x9a01_0005u64;
        let evals: Vec<F> = (0..1usize << num_vars)
            .map(|_| {
                state = state
                    .wrapping_mul(0x5851_f42d_4c95_7f2d)
                    .wrapping_add(0x1405_7b7e_f767_814f);
                Ring::from_u64(state >> 1)
            })
            .collect();
        let poly = DensePoly::from_field_evals(num_vars, &evals).unwrap();
        let output = backend
            .commit(
                scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let commitment = output.committed_group;
        let point: Vec<E> = (0..num_vars)
            .map(|index| Ring::from_u64(0x9a01_0006 + 7 * index as u64))
            .collect();
        let opening = lagrange_opening::<Cfg>(&evals, &point);
        drop(evals);
        let data = common::prove_input::<Cfg>(
            &point,
            &[opening],
            &commitment,
            output.private_handle,
            scheme.schedules(),
        );
        let proof = prove_matching_byte_model(scheme.schedules(), data.selection(), || {
            scheme.batched_prove(&setup, data, &backend, SESSION, BasisMode::Lagrange)
        });
        let verifier = scheme
            .verifier(scheme.setup_verifier(&setup).unwrap())
            .unwrap();
        let verify = |claims: &[E]| {
            let statement =
                common::verify_input::<Cfg>(&point, claims, &commitment, scheme.schedules());
            verifier.batched_verify(
                &proof,
                SESSION,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
        };
        verify(&[opening]).unwrap();
        assert!(verify(&[opening + <E as One>::one()]).is_err());
        let mut commitment_bytes = Vec::new();
        commitment
            .serialize_compressed(&mut commitment_bytes)
            .unwrap();
        golden_line(
            $label,
            PolynomialGroupLayout::singleton(num_vars),
            &commitment_bytes,
            &proof,
        )
    }};
}

#[test]
fn the_projected_l2_sets_fp128_dense_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let line = dense_row_golden_line!(Fp128DenseProjectedL2, 26, "fp128_dense_projected_l2");
        assert_golden(&line, GOLDEN_FP128_DENSE);
    });
}

#[test]
fn the_projected_l2_sets_fp128_one_hot_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let line = prove_and_verify_one_hot(
            set_catalog::<Fp128OneHotProjectedL2>(),
            "fp128_onehot_projected_l2",
            PolynomialGroupLayout::singleton(30),
        );
        assert_golden(&line, GOLDEN_FP128_ONE_HOT);
    });
}

#[test]
fn the_projected_l2_sets_fp64_dense_row_proves_and_verifies() {
    common::run_on_large_stack(|| {
        let line = dense_row_golden_line!(Fp64DenseProjectedL2, 26, "fp64_dense_projected_l2");
        assert_golden(&line, GOLDEN_FP64_DENSE);
    });
}
