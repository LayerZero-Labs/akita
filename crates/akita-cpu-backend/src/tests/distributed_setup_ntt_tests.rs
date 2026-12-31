//! Production distributed setup-offload NTT requirement regression.
use crate::opaque::{NttExecutionRequirements, NttOperationCluster};
use akita_config::proof_optimized::fp128;
use akita_config::RecursiveCommitmentConfig;
use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};
use akita_types::{centered_quotient_requires_i16_tail, NttCacheKey, NttTransformDomain};

type W8R2Cfg = RecursiveCommitmentConfig<fp128::OneHotMultiChunk>;

#[test]
fn w8r2_ntt_requirements_match_distributed_a_tail_decisions() {
    let base_catalog = akita_config::test_support::workspace_schedule_catalog::<
        fp128::OneHotMultiChunk,
    >(akita_params::MultiChunkProfileId::W8R2.cfg())
    .expect("base W8R2 catalog");
    let catalog = akita_config::test_support::workspace_schedule_catalog::<W8R2Cfg>(
        akita_params::MultiChunkProfileId::W8R2.cfg(),
    )
    .expect("recursive W8R2 catalog");
    let precommitted = base_catalog
        .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
            16, 1,
        )))
        .expect("independent row")
        .profiles()
        .final_group;
    // At nv 32 the two A matrices share a cache key. At nv 34 their
    // extents differ, so a tail requested for the wrong matrix is visible.
    for (nv, prefix_width) in [(32, 1_024), (34, 2_048)] {
        let key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: PolynomialGroupLayout::new(nv, 2),
            precommitteds: vec![precommitted, precommitted],
        };
        let resolved = catalog.resolve_key(&key).expect("W8R2 schedule");
        let schedule = resolved.schedule();
        let fold = &schedule.recursive_folds[0].params;
        assert_eq!(fold.witness_chunk.num_chunks, 8);
        let prefix = fold
            .setup_prefix()
            .expect("W8R2 first recursive fold must consume a setup prefix");
        let domain = NttTransformDomain::I16TailBothTransforms;
        let mut expected = Vec::new();
        for (matrix, shape, log_basis, num_digits_fold) in [
            (
                &fold.inner().matrix,
                (512, 1, 2_048),
                fold.open().digits.log_basis,
                fold.num_digits_fold(),
            ),
            (
                &prefix.profile.inner.matrix,
                (512, 2, prefix_width),
                prefix.opening.log_basis_open,
                prefix.opening.num_digits_fold,
            ),
        ] {
            assert_eq!(
                (
                    matrix.ring_dimension(),
                    matrix.output_rank(),
                    matrix.input_width()
                ),
                shape
            );
            let (negative, positive) =
                akita_params::sis::balanced_digit_representable_bounds(log_basis, num_digits_fold);
            let rhs_abs_bound = u64::try_from(
                negative
                    .max(positive)
                    .checked_mul(fold.witness_chunk.num_chunks as u128)
                    .expect("W8 aggregated fold bound"),
            )
            .expect("W8 aggregated fold bound fits u64");
            if centered_quotient_requires_i16_tail(
                matrix.sis_modulus_profile(),
                matrix.ring_dimension(),
                rhs_abs_bound,
            )
            .expect("W8 tail decision")
            {
                expected.push(
                    NttCacheKey::from_matrix_shape(shape.0, shape.1, shape.2, domain).unwrap(),
                );
            }
        }
        let requirements =
            NttExecutionRequirements::from_prove_schedule(schedule).expect("NTT requirements");
        let mut actual = requirements
            .entries()
            .iter()
            .filter(|entry| {
                entry.fold_level == 1
                    && entry.cluster == NttOperationCluster::RingSwitch
                    && entry.key.domain == domain
            })
            .map(|entry| entry.key)
            .collect::<Vec<_>>();
        actual.sort_by_key(|key| key.num_ring_elements);
        assert_eq!(actual, expected, "W8R2 witness and prefix tails at nv {nv}");
    }
}
