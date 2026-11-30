//! Canonical pricing of the binary root witness, and the smoke catalog.

use crate::claims;
use crate::config::BinaryRootConfig;
use akita_config::{policy_of, TrustedScheduleCatalog};
use akita_error::{checked, AkitaError};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout, ScheduleLookupKey,
    SetupContributionMode,
};
use akita_schedules::{RecursiveSetupSearchPolicy, SelectionPolicyId, ValidatedScheduleCatalog};
use akita_types::binary::{
    BinaryCommittedGroupManifest, BinaryRootGeometry, BinaryRootWitnessPlan,
    OrdinaryNativeRootPlan, PrimeClaimValue, PrimeGroupClaim, PrimePlaneClaim, PrimePlaneManifest,
    RootLaneLayout,
};

pub(crate) fn plan<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
    carrier: &akita_params::GroupCommitPhaseParams,
    ordinary: Option<akita_params::GroupCommitPhaseParams>,
    dimension: usize,
) -> Result<akita_planner::prime_planes::BinaryPrimePlanePrice, AkitaError> {
    let descriptor = claims::descriptor(log, C::FIELD, geometry)?;
    let manifest =
        BinaryCommittedGroupManifest::with_field_profile(descriptor.clone(), 0, carrier, C::FIELD)?;
    let claims = usize::from(shape != "binary-claim");
    let arity = checked::sum([log, 8]).ok_or(AkitaError::InvalidProof)?;
    // Only the claim count prices the planes; the canonical shape of a
    // claimed value differs between the fields.
    let coordinates = |value: u128| -> PrimeClaimValue {
        match C::FIELD.extension_degree() {
            1 => value.into(),
            _ => [value, value].into(),
        }
    };
    let prime = PrimePlaneManifest::with_field_profile(
        &descriptor,
        (claims > 0).then(|| PrimeGroupClaim {
            point: vec![coordinates(2); arity],
            evaluations: vec![PrimePlaneClaim {
                polynomial: 0,
                value: coordinates(0),
            }],
        }),
        C::FIELD,
    )?;
    let price = akita_planner::prime_planes::price_binary_root_planes(
        &manifest, &prime, dimension, ordinary,
    )?;
    let mut canonical = BinaryRootWitnessPlan::for_profile(
        &descriptor,
        manifest.a_rank(),
        dimension,
        manifest.field_profile(),
        prime.planes().len(),
    )?;
    if let Some(ordinary) = ordinary {
        let ordinary = OrdinaryNativeRootPlan::new(ordinary, canonical.ordinary_first_segment())?;
        canonical = canonical.with_ordinary(&ordinary)?;
    }
    let mut live = 0usize;
    let mut physical = 0usize;
    let interleaved = canonical.repacking().layout() == RootLaneLayout::InterleavedRuns;
    for (index, segment) in canonical.repacking().segments().iter().enumerate() {
        let natural = checked::product([
            segment.elements,
            segment.digits,
            segment.geometry.polynomial_modulus_dimension(),
            segment.geometry.coordinate_plane_count(),
        ])
        .ok_or(AkitaError::InvalidProof)?;
        live = checked::sum([live, natural]).ok_or(AkitaError::InvalidProof)?;
        let range = canonical.repacking().segment_range(index)?;
        if interleaved {
            println!(
                "witness_segment index={index} natural_cells={natural} start={} physical_cells={} run_lanes={}",
                range.start,
                range.len(),
                canonical.repacking().run_lanes(index)?
            );
        } else {
            physical = checked::sum([physical, range.len()]).ok_or(AkitaError::InvalidProof)?;
            println!(
                "witness_segment index={index} natural_cells={natural} physical_cells={}",
                range.len()
            );
        }
    }
    if interleaved {
        // Cells through the last segment, with the alignment gaps between
        // runs, rounded up to the live alignment.
        physical = canonical.repacking().live_len();
    }
    println!("witness natural_cells={live} physical_cells={physical} minimal_domain={} destination_dimension={dimension}",
        canonical.repacking().domain_len());
    if price.outgoing_domain_len != canonical.repacking().domain_len()
        || price.outgoing_physical_cells != physical
    {
        return Err(AkitaError::InvalidSetup(
            "planner and canonical witness disagree".into(),
        ));
    }
    println!("planner_price planes={} d_live_digits={} d_columns={} d_rank={} outgoing_ring_elements={} canonical_plan_matches=true", price.planes, price.d_live_digits, price.d_columns, price.d_rank, price.outgoing_ring_elements);
    Ok(price)
}

pub(crate) fn build<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
) -> Result<(TrustedScheduleCatalog<C>, ScheduleLookupKey), Box<dyn std::error::Error>> {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<C>(chunking);
    let mut direct_policy = policy;
    direct_policy.recursive_setup_planning = false;
    direct_policy.selection_policy = SelectionPolicyId::for_policy(false);
    direct_policy.recursive_setup_search_policy = RecursiveSetupSearchPolicy::Exhaustive;
    // Smoke retains the existing 18-variable ordinary fixture while reducing
    // the binary source; a 10-variable mixed search has no admitted schedule.
    let ordinary_key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(log.max(18)));
    let ordinary_row = if shape == "binary-and-prime-claims-plus-ordinary" {
        Some(akita_planner::find_schedule(
            &ordinary_key,
            C::committed_source_contract()?,
            &[],
            &direct_policy,
            C::ring_challenge_config,
        )?)
    } else {
        None
    };
    let ordinary_profile = ordinary_row
        .as_ref()
        .map(|r| r.schedule.root.params.own_group().profile);
    let start = log.max(18);
    for carrier_vars in start..=30 {
        let singleton = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(carrier_vars));
        let producer = if ordinary_profile.is_some() {
            Some(akita_planner::find_schedule(
                &singleton,
                C::committed_source_contract()?,
                &[],
                &direct_policy,
                C::ring_challenge_config,
            )?)
        } else {
            None
        };
        let carrier = producer
            .as_ref()
            .map(|p| p.schedule.root.params.own_group().profile);
        let key = if let (Some(ordinary), Some(carrier)) = (ordinary_profile, carrier) {
            ScheduleLookupKey {
                final_group: ordinary.group,
                precommitteds: vec![carrier],
                root_accumulated_setup_prefix_len: 0,
            }
        } else {
            singleton
        };
        let contract = C::committed_source_contract()?;
        let planned = match akita_planner::find_schedule_with_root_setup_mode(
            &key,
            contract,
            &vec![contract; key.precommitteds.len()],
            &policy,
            C::ring_challenge_config,
            SetupContributionMode::Recursive,
            ordinary_row.as_ref().map(|r| &r.schedule.root.params),
        ) {
            Ok(planned) => planned,
            Err(AkitaError::UnsupportedSchedule(reason)) => {
                println!("schedule_candidate carrier_vars={carrier_vars} rejected={reason}");
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let schedule = &planned.schedule;
        let first = schedule
            .recursive_folds
            .first()
            .ok_or("missing recursive fold")?;
        let Some(prefix) = first.params.setup_prefix() else {
            continue;
        };
        let dimension = first.params.role_dims().d_a();
        let carrier = carrier.unwrap_or(schedule.root.params.own_group().profile);
        let price = plan::<C>(log, shape, geometry, &carrier, ordinary_profile, dimension)?;
        let scheduled_domain = akita_params::witness_commitment_domain_len(
            schedule.root.output_witness_len,
            dimension,
        )?;
        println!(
            "schedule_candidate carrier_vars={carrier_vars} root_output={} scheduled_domain={scheduled_domain} prefix_domain={} typed_a_prefix_required_domain={}",
            schedule.root.output_witness_len,
            prefix.n_prefix()?,
            price.typed_prefix.domain_len
        );
        if schedule.root.output_witness_len < price.outgoing_physical_cells
            || scheduled_domain < price.outgoing_domain_len
            || prefix.n_prefix()? < price.typed_prefix.domain_len
        {
            continue;
        }
        let mut rows = Vec::new();
        if let Some(producer) = producer {
            rows.push((
                CommittedGroupBatchProfile {
                    final_group: producer.schedule.root.params.own_group().profile,
                    precommitteds: Vec::new(),
                },
                producer.schedule,
            ));
        }
        if let Some(ordinary) = ordinary_row.clone() {
            let profile = ordinary.schedule.root.params.own_group().profile;
            if !rows.iter().any(|(profiles, _)| {
                profiles.final_group == profile && profiles.precommitteds.is_empty()
            }) {
                rows.push((
                    CommittedGroupBatchProfile {
                        final_group: profile,
                        precommitteds: Vec::new(),
                    },
                    ordinary.schedule,
                ));
            }
        }
        rows.push((
            CommittedGroupBatchProfile {
                final_group: schedule.root.params.own_group().profile,
                precommitteds: key.precommitteds.clone(),
            },
            planned.schedule,
        ));
        let catalog = ValidatedScheduleCatalog::try_new(
            C::schedule_family_name(),
            rows,
            &policy,
            C::ring_challenge_config,
        )?;
        return Ok((TrustedScheduleCatalog::new(catalog, chunking)?, key));
    }
    Err("no runtime schedule covers the canonical binary witness and typed A prefix".into())
}

/// Price the binary root witness of `log` carriers against a direct 2^23
/// carrier profile, without planning the catalog: the rows of large sizes are
/// priced this way.
pub(crate) fn price_only<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut policy = policy_of::<C>(ChunkedWitnessCfg::default_non_chunked());
    policy.recursive_setup_planning = false;
    policy.selection_policy = SelectionPolicyId::for_policy(false);
    policy.recursive_setup_search_policy = RecursiveSetupSearchPolicy::Exhaustive;
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(23));
    let direct = akita_planner::find_schedule(
        &key,
        C::committed_source_contract()?,
        &[],
        &policy,
        C::ring_challenge_config,
    )?;
    let profiles = CommittedGroupBatchProfile {
        final_group: direct.schedule.root.params.own_group().profile,
        precommitteds: Vec::new(),
    };
    let direct = ValidatedScheduleCatalog::try_new(
        C::schedule_family_name(),
        [(profiles, direct.schedule)],
        &policy,
        C::ring_challenge_config,
    )?;
    let carrier = direct.resolve_key(&key)?.profiles().final_group;
    let ordinary = if shape == "binary-and-prime-claims-plus-ordinary" {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(log.max(18)));
        let planned = akita_planner::find_schedule(
            &key,
            C::committed_source_contract()?,
            &[],
            &policy,
            C::ring_challenge_config,
        )?;
        Some(planned.schedule.root.params.own_group().profile)
    } else {
        None
    };
    let price = plan::<C>(log, shape, geometry, &carrier, ordinary, 64)?;
    println!(
        "typed_a_prefix natural_cells={} required_domain={}",
        price.typed_prefix.natural_len, price.typed_prefix.domain_len
    );
    println!("price_only=true proof_measured=false");
    Ok(())
}
