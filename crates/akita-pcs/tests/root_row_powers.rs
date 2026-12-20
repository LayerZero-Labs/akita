//! Both configurations share the same catalog, setup, commitments and public statement.
#![cfg(feature = "root-row-powers")]

use crate::common::*;
use akita_challenges::FoldChallengeDistribution;
use akita_config::{transcript_instance_descriptor, RingDimensionSchedule, RootRowBatching};
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_error::AkitaError;
use akita_params::{ChunkedWitnessCfg, DecompositionParams, SisModulusProfileId};
use akita_serialization::AkitaDeserialize;
use akita_types::{AkitaInstanceDescriptor, ProtocolFeatureSet};
use akita_verifier::SetupPolicy;

#[derive(Clone)]
struct Powers;

impl CommitmentConfig for Powers {
    type Field = F;
    type ExtField = F;

    const ROOT_ROW_BATCHING: RootRowBatching = RootRowBatching::TwoSingletonPowers;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = OneHotCfg::RING_DIMENSION_SCHEDULE;

    fn schedule_family_name() -> &'static str {
        OneHotCfg::schedule_family_name()
    }

    fn decomposition() -> DecompositionParams {
        OneHotCfg::decomposition()
    }

    fn ring_challenge_config(d: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        OneHotCfg::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        OneHotCfg::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        OneHotCfg::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        OneHotCfg::inner_basis_range()
    }

    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        OneHotCfg::committed_source_class()
    }
}

#[test]
fn selecting_powers_for_a_singleton_fails_during_plan_derivation() {
    let scheme = load_workspace_scheme::<Powers>(ChunkedWitnessCfg::default_non_chunked()).unwrap();
    let key =
        akita_params::ScheduleLookupKey::single(akita_params::PolynomialGroupLayout::singleton(14));
    let row = scheme.schedules().resolve_key(&key).unwrap();
    let layout = row.profiles().opening_layout().unwrap();
    assert!(akita_config::derive_transcript_grinding_plan::<OneHotCfg>(
        row.schedule(),
        &layout,
        None
    )
    .is_ok());
    assert!(matches!(
        akita_config::derive_transcript_grinding_plan::<Powers>(row.schedule(), &layout, None),
        Err(AkitaError::InvalidSetup(_))
    ));
}

#[test]
fn same_statement_accepts_only_its_configured_root_row() {
    init_rayon_pool();
    run_on_large_stack(|| {
        const SESSION: &[u8] = b"ordinary-root-row";
        const BASIS: BasisMode = BasisMode::Lagrange;
        let chunking = ChunkedWitnessCfg::default_non_chunked();
        let plain = load_workspace_scheme::<OneHotCfg>(chunking).unwrap();
        let powers = load_workspace_scheme::<Powers>(chunking).unwrap();
        let setup = plain.setup_prover(16, 2).unwrap();
        let backend = CpuBackend::new(setup.expanded.clone()).unwrap();
        let polys = [
            make_onehot_poly::<OneHotCfg>(14, 17),
            make_onehot_poly::<OneHotCfg>(16, 23),
        ];
        let first = backend
            .commit(
                plain.schedules(),
                &backend.import_source(vec![polys[0].clone()]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let pre = PrecommittedGroupProfiles::from_profiles(vec![*first.committed_group.profile()])
            .unwrap();
        let second = backend
            .commit(
                plain.schedules(),
                &backend.import_source(vec![polys[1].clone()]).unwrap(),
                GroupContext::scheduler_with_precommitted_groups(&pre),
            )
            .unwrap();
        let commitments = [first.committed_group, second.committed_group];
        let handles = vec![first.private_handle, second.private_handle];
        let profiles = akita_params::CommittedGroupBatchProfile::from_profiles(
            commitments.iter().map(|c| *c.profile()).collect(),
        )
        .unwrap();
        let row = plain.schedules().resolve_profiles(&profiles, 0).unwrap();
        assert_eq!(
            row.selection(),
            powers
                .schedules()
                .resolve_profiles(&profiles, 0)
                .unwrap()
                .selection()
        );
        let layout = profiles.opening_layout().unwrap();

        let (base_plan, base_bytes) = transcript_instance_descriptor::<F, OneHotCfg>(
            setup.expanded.descriptor(),
            &layout,
            row.selection(),
            row.schedule(),
            BASIS,
            None,
            Ok,
        )
        .unwrap();
        let (selected_plan, selected_bytes) = transcript_instance_descriptor::<F, Powers>(
            setup.expanded.descriptor(),
            &layout,
            row.selection(),
            row.schedule(),
            BASIS,
            None,
            Ok,
        )
        .unwrap();
        assert_eq!(base_plan.runs(), selected_plan.runs());
        assert_ne!(base_bytes, selected_bytes);
        let mut descriptor = AkitaInstanceDescriptor::deserialize_uncompressed_exact(
            &base_bytes,
            &ProtocolFeatureSet {
                zk: OneHotCfg::IS_ZK,
            },
        )
        .unwrap();
        assert_eq!(descriptor.grinding.plan_digest, base_plan.digest().unwrap());
        descriptor.grinding.plan_digest = selected_plan.digest().unwrap();
        assert_eq!(descriptor.canonical_bytes().unwrap(), selected_bytes);
        // A root selector cannot silently substitute the old plan.
        assert!(transcript_instance_descriptor::<F, Powers>(
            setup.expanded.descriptor(),
            &layout,
            row.selection(),
            row.schedule(),
            BASIS,
            None,
            |_| Ok(base_plan),
        )
        .is_err());

        let points = [random_point(14, 31), random_point(16, 37)];
        let mut owned = Vec::new();
        let mut borrowed = Vec::new();
        for (i, commitment) in commitments.iter().enumerate() {
            let group = row.schedule().root.params.group_params(&layout, i).unwrap();
            let value = opening_from_poly_for_layout(&polys[i], &points[i], &group, BASIS);
            let claim =
                PolynomialGroupClaims::new(points[i].clone(), vec![value], commitment).unwrap();
            owned.push(claim.map_commitment(|&group| group.clone()));
            borrowed.push(claim);
        }
        let claims = OpeningClaims::from_groups(owned).unwrap();
        let statement = selected_statement::<OneHotCfg>(
            OpeningClaims::from_groups(borrowed).unwrap(),
            plain.schedules(),
        );
        let old = plain
            .batched_prove(
                &setup,
                selected_prover_data::<OneHotCfg>(
                    claims.clone(),
                    handles.clone(),
                    plain.schedules(),
                ),
                &backend,
                SESSION,
                BASIS,
            )
            .unwrap();
        let new = powers
            .batched_prove(
                &setup,
                selected_prover_data::<Powers>(claims, handles, powers.schedules()),
                &backend,
                SESSION,
                BASIS,
            )
            .unwrap();
        assert_ne!(old, new);

        let ordinary = plain
            .verifier(plain.setup_verifier(&setup).unwrap())
            .unwrap();
        let selected = powers
            .verifier(powers.setup_verifier(&setup).unwrap())
            .unwrap();
        for (proof, expect_powers) in [(&old, false), (&new, true)] {
            let verify_plain = ordinary.batched_verify(
                proof,
                SESSION,
                statement.clone(),
                BASIS,
                SetupPolicy::Check(None),
            );
            let verify_powers = selected.batched_verify(
                proof,
                SESSION,
                statement.clone(),
                BASIS,
                SetupPolicy::Check(None),
            );
            assert_eq!(verify_plain.is_ok(), !expect_powers, "{verify_plain:?}");
            assert_eq!(verify_powers.is_ok(), expect_powers, "{verify_powers:?}");
        }
    });
}
