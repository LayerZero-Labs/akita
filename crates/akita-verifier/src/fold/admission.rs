use akita_error::AkitaError;
use akita_types::opening_claims::GroupClaimKind;
use akita_types::proof::commitment::CommittedGroupKind;
use akita_types::CommittedGroup;
use jolt_field::Field;

/// Extension seam: validate the payload according to its committed group kind.
/// Tracking issue: <https://github.com/LayerZero-Labs/akita/issues/285>.
pub(super) fn validate_group_payload<F: Field>(
    committed: &CommittedGroup<F>,
    kind: &GroupClaimKind,
    field_bits: u32,
) -> Result<(), AkitaError> {
    let descriptor = committed.profile();
    descriptor.validate_frozen_precommit(field_bits)?;
    match (committed.kind(), kind) {
        (CommittedGroupKind::Ordinary, GroupClaimKind::Ordinary) => {}
        #[cfg(feature = "binary")]
        (
            CommittedGroupKind::Binary(manifest),
            GroupClaimKind::Binary {
                manifest: claim_manifest,
                claim,
                prime,
            },
        ) => {
            if manifest != claim_manifest.as_ref() {
                return Err(AkitaError::InvalidInput(
                    "binary claim manifest differs from its commitment".into(),
                ));
            }
            manifest.validate_carrier(descriptor)?;
            claim.validate(manifest.descriptor())?;
            prime.validate(manifest.descriptor())?;
            if committed.rows().coeff_len() != manifest.payload_coefficients()? {
                return Err(AkitaError::InvalidInput(
                    "binary commitment length does not match its manifest".into(),
                ));
            }
            return Ok(());
        }
        // Dependency features can expose kinds whose verifier handler is disabled.
        #[allow(unreachable_patterns)]
        _ => {
            return Err(AkitaError::InvalidInput(
                "opening claim kind differs from its commitment".into(),
            ));
        }
    }
    let plan = descriptor.outer_compression_plan()?;
    if committed.commitment().rows().coeff_len() != plan.terminal_coefficients() {
        return Err(AkitaError::InvalidInput(
            "commitment length does not match its compression chain".to_string(),
        ));
    }
    Ok(())
}

/// Refuse a batch in which the claim kind of any group is not ordinary.
///
/// An ordinary root applies the ordinary opening relation to every group and
/// reads no group's kind afterwards. Its other checks tell the kinds apart
/// only by the committed row width, after the digests of the earlier groups
/// are absorbed, so a group of another kind whose payload had the ordinary
/// row width would be replayed under a relation it does not claim. The root
/// calls this before it absorbs or draws anything.
pub(super) fn require_ordinary_groups<'a>(
    kinds: impl IntoIterator<Item = &'a GroupClaimKind>,
) -> Result<(), AkitaError> {
    if kinds
        .into_iter()
        .any(|kind| !matches!(kind, GroupClaimKind::Ordinary))
    {
        return Err(AkitaError::InvalidInput(
            "an ordinary root admits only ordinary groups".into(),
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "binary"))]
mod tests {
    use super::*;
    use akita_params::binary_setup::BinaryFieldProfile;
    use akita_params::sis::{
        sis_table_key_for_linf_bound, InnerCommitMatrixParams, OuterCommitMatrixParams,
        SisMatrixRole, SisModulusProfileId, SisTableDigest, DEFAULT_SIS_SECURITY_POLICY,
    };
    use akita_params::{
        BlockGeometry, CommitmentSliceCount, GadgetDigits, GroupCommitPhaseParams,
        PolynomialGroupLayout, RoleParams,
    };
    use akita_types::binary::{
        BinaryCommittedGroupManifest, BinaryIndexMap, BinarySourceDescriptor, BinaryWordClaim,
        PrimePlaneManifest,
    };
    use akita_types::{Commitment, RingVec};
    use jolt_field::{Prime64Offset59 as F, Zero};

    /// Carrier profile shared by the binary groups of these tests.
    fn carrier_profile() -> GroupCommitPhaseParams {
        let key = |role| {
            sis_table_key_for_linf_bound(
                DEFAULT_SIS_SECURITY_POLICY,
                SisTableDigest::CURRENT,
                SisModulusProfileId::Q64Offset59,
                role,
                64,
                3,
            )
            .unwrap()
        };
        let inner =
            InnerCommitMatrixParams::try_new_with_min_rank(key(SisMatrixRole::Inner), 1).unwrap();
        let outer = OuterCommitMatrixParams::try_new_with_min_rank(
            key(SisMatrixRole::Outer),
            inner.output_rank(),
        )
        .unwrap();
        GroupCommitPhaseParams {
            version: GroupCommitPhaseParams::VERSION,
            group: PolynomialGroupLayout::singleton(6),
            blocks: BlockGeometry::new(1, 1, 1),
            outer_slice_count: CommitmentSliceCount::ONE,
            blinding_cols: 0,
            inner: RoleParams::new(GadgetDigits::new(1, 1), inner),
            outer: RoleParams::new(GadgetDigits::new(1, 1), outer),
        }
    }

    /// Manifest and claim kind of a binary group of `owners` polynomials over
    /// `columns` columns, carried by `profile`.
    fn binary_kind(
        profile: &GroupCommitPhaseParams,
        columns: usize,
        owners: usize,
    ) -> (BinaryCommittedGroupManifest, GroupClaimKind) {
        let index = BinaryIndexMap::new(128, 4 * columns, 4 * columns, columns).unwrap();
        let profiles = BinaryCommittedGroupManifest::profiles_for_field(
            &index,
            owners,
            7,
            BinaryFieldProfile::P64,
        )
        .unwrap();
        let ids = (0..owners)
            .map(|owner| {
                let mut id = [0; 32];
                id[..8].copy_from_slice(&(owner as u64).to_le_bytes());
                id
            })
            .collect();
        let descriptor = BinarySourceDescriptor::new(index, ids, profiles).unwrap();
        let split = descriptor.index_map().claim_variable_split();
        let claim = BinaryWordClaim::new(
            &descriptor,
            [0; 32],
            vec![[0; 16]; split.intra_carrier + split.carrier_address],
            [0; 16],
        )
        .unwrap();
        let prime =
            PrimePlaneManifest::with_field_profile(&descriptor, None, BinaryFieldProfile::P128)
                .unwrap();
        let manifest = BinaryCommittedGroupManifest::with_field_profile(
            descriptor,
            7,
            profile,
            BinaryFieldProfile::P64,
        )
        .unwrap();
        let kind = GroupClaimKind::Binary {
            manifest: Box::new(manifest.clone()),
            claim,
            prime,
        };
        (manifest, kind)
    }

    #[test]
    fn binary_source_payload_admission_uses_each_manifest_rank() {
        let profile = carrier_profile();
        let mut previous_kind = None;
        for (columns, owners, rank) in [
            (1, 1, 1),
            (2, 1, 2),
            (256, 2, 3),
            (256, 128, 4),
            (256, 4096, 5),
        ] {
            let (manifest, kind) = binary_kind(&profile, columns, owners);
            let payload = Commitment::new(RingVec::from_coeffs(vec![F::zero(); 64 * rank]));
            let committed = CommittedGroup::new_binary(profile, payload, manifest).unwrap();
            validate_group_payload(&committed, &kind, 64).unwrap();
            if let Some(previous) = &previous_kind {
                assert!(validate_group_payload(&committed, previous, 64).is_err());
            }
            assert!(validate_group_payload(&committed, &GroupClaimKind::Ordinary, 64).is_err());
            assert!(validate_group_payload(&committed, &kind, 128).is_err());
            previous_kind = Some(kind);
        }
    }

    #[test]
    fn ordinary_root_refuses_a_later_group_of_another_kind() {
        let (_, binary) = binary_kind(&carrier_profile(), 1, 1);
        let ordinary = GroupClaimKind::Ordinary;
        require_ordinary_groups([&ordinary, &ordinary]).unwrap();
        for kinds in [[&ordinary, &binary], [&binary, &ordinary]] {
            assert!(matches!(
                require_ordinary_groups(kinds),
                Err(AkitaError::InvalidInput(message))
                    if message == "an ordinary root admits only ordinary groups"
            ));
        }
        // A group of another kind between two ordinary ones.
        assert!(matches!(
            require_ordinary_groups([&ordinary, &binary, &ordinary]),
            Err(AkitaError::InvalidInput(message))
                if message == "an ordinary root admits only ordinary groups"
        ));
        // A group of another kind after two ordinary ones.
        assert!(matches!(
            require_ordinary_groups([&ordinary, &ordinary, &binary]),
            Err(AkitaError::InvalidInput(message))
                if message == "an ordinary root admits only ordinary groups"
        ));
    }

    #[test]
    fn ordinary_root_entry_refuses_a_batch_whose_second_group_is_binary() {
        use akita_config::proof_optimized::fp128::OneHot;
        use akita_params::{
            BasisMode, ChallengeFieldOrder, FlatMatrix, GrindingPlan, OpeningClaimsLayout,
            ScheduleLookupKey,
        };
        use akita_types::{
            AkitaExpandedSetup, AkitaSetupDescriptor, AkitaVerifierSetup, OpeningClaims,
            PolynomialGroupClaims, SetupPrefixVerifierRegistry,
        };
        use std::sync::Arc;

        type E = jolt_field::Ext2<F>;

        let profile = carrier_profile();
        let (manifest, kind) = binary_kind(&profile, 1, 1);
        let GroupClaimKind::Binary { claim, .. } = kind else {
            panic!("a binary claim kind");
        };
        let payload = Commitment::new(RingVec::from_coeffs(vec![F::zero(); 64]));
        let committed = CommittedGroup::new_binary(profile, payload, manifest).unwrap();
        let layout = committed.profile().group;
        // The first group claims the ordinary relation, the second the binary one.
        let ordinary = PolynomialGroupClaims::new(
            vec![E::zero(); layout.num_vars()],
            vec![E::zero(); layout.num_polynomials()],
            &committed,
        )
        .unwrap();
        let binary: PolynomialGroupClaims<'_, E, CommittedGroup<F>> =
            PolynomialGroupClaims::new_binary(committed.clone(), claim).unwrap();
        let binary = binary.map_commitment(|_| &committed);
        let claims = OpeningClaims::from_groups(vec![ordinary, binary]).unwrap();
        let opening_batch = OpeningClaimsLayout::from_groups(vec![layout, layout]).unwrap();

        // The refusal precedes every use of the schedule, the setup and the
        // transcript, so these only need to exist.
        let catalog = akita_config::test_support::workspace_schedule_catalog::<OneHot>(
            akita_params::ChunkedWitnessCfg::default_non_chunked(),
        )
        .expect("workspace schedule catalog");
        let schedule = catalog
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
                15, 1,
            )))
            .expect("adaptive schedule")
            .schedule()
            .clone();
        let setup = AkitaVerifierSetup::from_parts(
            Arc::new(
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                    AkitaSetupDescriptor {
                        max_num_vars: 1,
                        max_num_batched_polys: 1,
                        num_field_elements: 64,
                        setup_seed: [9; 32].into(),
                    },
                    FlatMatrix::from_flat_data(vec![F::zero(); 64]),
                ),
            ),
            SetupPrefixVerifierRegistry::new([9; 32].into()),
        )
        .expect("matching public-matrix identity");
        let plan = GrindingPlan::new(
            Vec::new(),
            ChallengeFieldOrder::from_full_capacity(128).unwrap(),
        )
        .unwrap();
        let proof: Vec<u8> = Vec::new();
        let mut state = akita_transcript::new_verifier_channel(b"ordinary-root-entry", &proof);
        akita_transcript::bind_instance(&mut state, b"fixture").unwrap();
        let mut grinding = akita_types::VerifierGrinding::new(&mut state, &plan);
        let mut setup_policy = crate::SetupPolicy::Check(None);

        let result = super::super::ordinary_root::verify_root::<F, E, _>(
            &setup,
            &mut grinding,
            &claims,
            claims.flat_evaluations(),
            &opening_batch,
            BasisMode::Lagrange,
            &schedule.root_fold().params,
            schedule.recursive_folds.first(),
            &schedule.terminal,
            &mut setup_policy,
            &mut crate::stages::stage2::PendingSetupChecks::new(),
        );
        assert!(matches!(
            result,
            Err(AkitaError::InvalidInput(message))
                if message == "an ordinary root admits only ordinary groups"
        ));
    }
}
