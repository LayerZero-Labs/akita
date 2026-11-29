//! Several binary sources, committed separately, in one grouped P128 root
//! (`akita_types::binary_source::grouped_root`), end to end: honest openings of
//! two and three slots, and rejections of forged, swapped and mixed slots,
//! false claims, D/projection/byte faults and truncation.
#![cfg(feature = "labinius-trinomial")]

mod common;
#[path = "binary_source_end_to_end/stage3_catalog.rs"]
mod stage3_catalog;

use akita_algebra::binary::{BinaryField128, BinaryField162};
use akita_challenges::FoldChallengeDistribution;
use akita_config::{
    policy_of, proof_optimized::fp128::DenseBounded, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_error::AkitaError;
use akita_params::binary_setup::BinaryFieldProfile;
use akita_params::{
    sis::CommittedSourceClass, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    DecompositionParams, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
    SetupContributionMode, SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_schedules::ValidatedScheduleCatalog;
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::binary_source::{
    grouped_envelope_prefix, BinaryCommittedGroupManifest, BinaryIndexMap, BinarySourceDescriptor,
    BinaryWordClaim, GroupedRootLayout,
};
use akita_types::{CommittedGroup, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use common::{init_rayon_pool, run_on_large_stack, selected_prover_data, selected_statement};
use jolt_field::Prime128Offset275;
use jolt_transcript::BytesMsg;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

type F = Prime128Offset275;

/// The binary-source fixtures' ordinary suffix configuration (as in
/// `binary_source_end_to_end.rs`), explicitly selected by this test.
#[derive(Clone)]
struct BinaryTestSuffix;

impl CommitmentConfig for BinaryTestSuffix {
    type Field = F;
    type ExtField = F;

    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        DenseBounded::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: DenseBounded::decomposition().log_basis,
            log_commit_bound: 5,
            log_open_bound: Some(128),
        }
    }

    fn ring_challenge_config(dimension: usize) -> Result<FoldChallengeDistribution, AkitaError> {
        DenseBounded::ring_challenge_config(dimension)
    }

    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q128Offset275
    }

    fn opening_basis_range() -> (u32, u32) {
        DenseBounded::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        DenseBounded::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        DenseBounded::committed_source_class()
    }

    fn recursive_setup_planning() -> bool {
        true
    }

    fn schedule_family_name() -> &'static str {
        "binary_source_stage3_fixture"
    }
}

fn host(value: u128) -> BinaryField128 {
    BinaryField128::from_words([value as u64, (value >> 64) as u64])
}

fn encoding(value: BinaryField128) -> [u8; 16] {
    let [low, high] = value.to_words();
    (u128::from(low) | (u128::from(high) << 64)).to_le_bytes()
}

/// Independent word MLE of the source at `point`.
fn claim_at(descriptor: &BinarySourceDescriptor, carriers: &[u128], seed: u128) -> BinaryWordClaim {
    let width = descriptor.index_map().word_width();
    let mask = u128::MAX >> (128 - width);
    let mut values = carriers
        .iter()
        .flat_map(|carrier| {
            (0..128 / width).map(move |slot| host((carrier >> (slot * width)) & mask))
        })
        .collect::<Vec<_>>();
    let split = descriptor.index_map().claim_variable_split();
    let point = (0..split.intra_carrier + split.carrier_address)
        .map(|axis| host(seed + 31 + axis as u128 * 17))
        .collect::<Vec<_>>();
    for &coordinate in &point {
        values = values
            .chunks_exact(2)
            .map(|pair| (BinaryField128::ONE + coordinate) * pair[0] + coordinate * pair[1])
            .collect();
    }
    BinaryWordClaim::new(
        descriptor,
        descriptor.polynomials()[0],
        point.iter().copied().map(encoding).collect(),
        encoding(values[0]),
    )
    .unwrap()
}

fn carriers(count: usize, salt: u128) -> Vec<u128> {
    (0..count)
        .map(|index| {
            0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835u128
                .wrapping_mul(2 * (index as u128 + salt) + 1)
                .rotate_left(index as u32 + salt as u32)
        })
        .collect()
}

/// One slot: `carriers` carriers of 128 bits over `columns` columns, word
/// width `width`, its own polynomial id.
#[derive(Clone, Copy, Debug)]
struct SlotShape {
    carriers: usize,
    columns: usize,
    width: usize,
    id: u8,
}

fn descriptor(shape: SlotShape) -> BinarySourceDescriptor {
    let index = BinaryIndexMap::new(
        shape.width,
        shape.carriers * (128 / shape.width),
        shape.carriers,
        shape.columns,
    )
    .unwrap();
    let profiles =
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, BinaryFieldProfile::P128)
            .unwrap();
    BinarySourceDescriptor::new(index, vec![[shape.id; 32]], profiles).unwrap()
}

/// A grouped row for `slots` slots: the carrier producer and the grouped key
/// (`slots - 1` precommitted carriers, then the final group) planned by the
/// ordinary planner with a recursive typed-prefix successor. As in
/// `binary_source_end_to_end.rs`, the planned root's output witness and
/// prefix slot hold the small grouped root; the downstream certified rows come
/// from the native transition instead. Planned once per slot count and
/// cached under the test target.
fn grouped_catalog(
    slots: usize,
) -> (
    TrustedScheduleCatalog<BinaryTestSuffix>,
    Vec<GroupCommitPhaseParams>,
) {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<BinaryTestSuffix>(chunking);
    let fixtures = stage3_catalog::catalog();
    let singleton = |vars| ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
    let producer = fixtures.resolve_key(&singleton(18)).unwrap();
    let carrier = producer.profiles().final_group;
    let key = ScheduleLookupKey {
        final_group: PolynomialGroupLayout::singleton(18),
        precommitteds: vec![carrier; slots - 1],
        root_accumulated_setup_prefix_len: 0,
    };
    let cache = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "binary-source-grouped-{slots}-{}.aks",
        akita_params::DEV_PROTOCOL
    ));
    let catalog = match std::fs::read(&cache).ok().and_then(|bytes| {
        ValidatedScheduleCatalog::from_artifact_bytes(
            &bytes,
            BinaryTestSuffix::schedule_family_name(),
            &policy,
            BinaryTestSuffix::ring_challenge_config,
        )
        .ok()
    }) {
        Some(catalog) => catalog,
        None => {
            let contract = BinaryTestSuffix::committed_source_contract().unwrap();
            let seed = akita_planner::find_schedule_with_root_setup_mode(
                &key,
                contract,
                &vec![contract; key.precommitteds.len()],
                &policy,
                BinaryTestSuffix::ring_challenge_config,
                SetupContributionMode::Recursive,
                None,
            )
            .expect("grouped schedule");
            let profiles = CommittedGroupBatchProfile {
                final_group: seed.schedule.root.params.own_group().profile,
                precommitteds: key.precommitteds.clone(),
            };
            let catalog = ValidatedScheduleCatalog::try_new(
                BinaryTestSuffix::schedule_family_name(),
                vec![
                    (producer.profiles().clone(), producer.schedule().clone()),
                    (profiles, seed.schedule),
                ],
                &policy,
                BinaryTestSuffix::ring_challenge_config,
            )
            .expect("grouped catalog");
            let _ = std::fs::write(&cache, catalog.to_artifact_bytes().unwrap());
            catalog
        }
    };
    let catalog = TrustedScheduleCatalog::new(catalog, chunking).unwrap();
    let final_group = catalog
        .resolve_key(&key)
        .expect("grouped row")
        .profiles()
        .final_group;
    let mut carriers = vec![carrier; slots - 1];
    carriers.push(final_group);
    (catalog, carriers)
}

/// What a run changes from the honest grouped opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attack {
    /// The verifier's statement has another commitment for this slot.
    ForgedCommitment(usize),
    /// The verifier's statement has slots 0 and 1 swapped.
    SwappedSlots,
    /// The verifier's statement has another source's commitment and true
    /// claim for this slot (a different program).
    MixedSlot(usize),
    /// The verifier's claim value on this slot is off by one bit.
    FalseValue(usize),
    /// One proof byte flipped at this fraction of the proof (per mille).
    FlippedByte(usize),
    /// One proof byte flipped at every multiple of this stride, one at a time:
    /// every message of every slot (field-switch partials and rounds, D, the
    /// nonces, the outgoing commitment, J values) is bound.
    FlippedEvery(usize),
    /// The verifier's statement repeats slot 1 in place of slot 0.
    DuplicatedSlot,
    /// The verifier's statement lacks this slot.
    DroppedSlot(usize),
    Truncated,
    Extended,
}

fn run_grouped(shapes: &[SlotShape], attacks: &[Attack]) -> Vec<u8> {
    let (catalog, carriers_profiles) = grouped_catalog(shapes.len());
    let scheme = AkitaCommitmentScheme::<BinaryTestSuffix>::new(catalog);
    let setup = scheme.setup_prover(18, shapes.len()).unwrap();
    let backend = Arc::new(CpuBackend::new(setup.expanded.clone()).unwrap());
    let mut manifests = Vec::new();
    let mut words = Vec::new();
    let mut claims = Vec::new();
    let mut commitments = Vec::new();
    let mut handles = Vec::new();
    for (index, (&shape, carrier)) in shapes.iter().zip(&carriers_profiles).enumerate() {
        let descriptor = descriptor(shape);
        let manifest = BinaryCommittedGroupManifest::with_field_profile(
            descriptor.clone(),
            0,
            carrier,
            BinaryFieldProfile::P128,
        )
        .unwrap();
        let source = carriers(shape.carriers, index as u128 * 1000);
        let committed = backend
            .commit_binary_carriers(
                scheme.schedules(),
                manifest.clone(),
                *carrier,
                std::slice::from_ref(&source),
                GroupContext::explicit(carrier),
            )
            .unwrap();
        let attached = backend
            .attach_binary_carriers(&committed.private_handle, std::slice::from_ref(&source))
            .unwrap();
        claims.push(claim_at(&descriptor, &source, index as u128 * 7));
        commitments.push(committed.committed_group);
        handles.push(attached);
        manifests.push(manifest);
        words.push(source);
    }
    let groups = commitments
        .iter()
        .zip(&claims)
        .map(|(commitment, claim)| {
            PolynomialGroupClaims::<F, _>::new_binary(commitment.clone(), claim.clone()).unwrap()
        })
        .collect::<Vec<_>>();
    let data = selected_prover_data::<BinaryTestSuffix>(
        OpeningClaims::from_groups(groups).unwrap(),
        handles.clone(),
        scheme.schedules(),
    );
    let resolved = scheme
        .schedules()
        .resolve_selection(data.selection())
        .unwrap();
    let first_prefix = resolved.schedule().recursive_folds[0]
        .params
        .setup_prefix()
        .unwrap()
        .slot_id()
        .unwrap();
    let later_prefixes = resolved
        .schedule()
        .recursive_folds
        .iter()
        .skip(1)
        .filter_map(|fold| fold.params.setup_prefix().and_then(|p| p.slot_id()))
        .collect::<Vec<_>>();
    let destination = resolved.schedule().recursive_folds[0].params.d_a();
    let refs = manifests.iter().collect::<Vec<_>>();
    let layout = GroupedRootLayout::new(&refs, destination).unwrap();
    let envelope_manifest = layout.envelope_manifest();
    let envelope = grouped_envelope_prefix(&refs, destination).unwrap();
    let prefixes = backend
        .prepare_binary_typed_prefixes(envelope_manifest, &envelope, &first_prefix, &later_prefixes)
        .unwrap();
    let ordinary_verifier_setup = scheme.setup_verifier(&setup).unwrap();
    let verifier_setup = backend
        .prepare_binary_typed_verifier_setup(
            &ordinary_verifier_setup,
            envelope_manifest,
            &envelope,
            &first_prefix,
            &prefixes.get(&first_prefix).unwrap().public,
        )
        .unwrap();
    let prove = |data| {
        let mut prover = new_prover_channel(b"binary-source-grouped-v1");
        prover.public_message(&BytesMsg(b"application-prefix"));
        let mut registry = akita_prover::BackendRegistry::<BinaryTestSuffix>::new().unwrap();
        let root = registry.register(backend.as_ref(), &prefixes).unwrap();
        let mut route =
            akita_prover::FixedFoldRoute::new(vec![root; resolved.schedule().num_fold_levels()]);
        akita_prover::batched_prove_embedded::<BinaryTestSuffix, _>(
            setup.expanded.descriptor(),
            scheme.schedules(),
            &registry,
            data,
            &mut prover,
            BasisMode::Lagrange,
            &mut route,
        )
        .map(|()| prover.narg_string().to_vec())
    };
    let proof = prove(data).expect("honest grouped proof");
    eprintln!(
        "grouped root: {} slots {:?}, live span {}, proof {} bytes",
        shapes.len(),
        shapes
            .iter()
            .map(|s| (s.carriers, s.columns))
            .collect::<Vec<_>>(),
        layout.live_end(),
        proof.len()
    );
    let selection = {
        let groups = commitments
            .iter()
            .zip(&claims)
            .map(|(commitment, claim)| {
                PolynomialGroupClaims::<F, _>::new_binary(commitment.clone(), claim.clone())
                    .unwrap()
                    .map_commitment(|_| commitment)
            })
            .collect::<Vec<_>>();
        selected_statement::<BinaryTestSuffix>(
            OpeningClaims::from_groups(groups).unwrap(),
            scheme.schedules(),
        )
        .selection()
    };
    let verify = |commitments: &[CommittedGroup<F>], claims: &[BinaryWordClaim], proof: &[u8]| {
        let verifier = scheme.verifier(verifier_setup.clone()).unwrap();
        catch_unwind(AssertUnwindSafe(|| {
            let groups = commitments
                .iter()
                .zip(claims)
                .map(|(commitment, claim)| {
                    PolynomialGroupClaims::<F, _>::new_binary(commitment.clone(), claim.clone())
                        .map(|group| group.map_commitment(|_| commitment))
                })
                .collect::<Result<Vec<_>, _>>()?;
            // The verifier's own row: the selection of the honest statement.
            let statement = akita_types::GroupBatchStatement::new(
                selection,
                OpeningClaims::from_groups(groups)?,
            )?;
            let mut replay = new_verifier_channel(b"binary-source-grouped-v1", proof);
            replay.public_message(&BytesMsg(b"application-prefix"));
            verifier
                .batched_verify_embedded(
                    &mut replay,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )
                .and_then(|pending| pending.check_eof(replay))
        }))
        .expect("the verifier panicked")
    };
    verify(&commitments, &claims, &proof).expect("honest grouped proof verifies");
    for &attack in attacks {
        let (mut commitments, mut claims, mut proof) =
            (commitments.clone(), claims.clone(), proof.clone());
        match attack {
            Attack::ForgedCommitment(slot) => {
                let mut forged = words[slot].clone();
                forged[0] ^= 1;
                commitments[slot] = backend
                    .commit_binary_carriers(
                        scheme.schedules(),
                        manifests[slot].clone(),
                        carriers_profiles[slot],
                        std::slice::from_ref(&forged),
                        GroupContext::explicit(&carriers_profiles[slot]),
                    )
                    .unwrap()
                    .committed_group;
            }
            Attack::SwappedSlots => {
                commitments.swap(0, 1);
                claims.swap(0, 1);
            }
            Attack::MixedSlot(slot) => {
                let other = carriers(shapes[slot].carriers, 0xdead + slot as u128);
                commitments[slot] = backend
                    .commit_binary_carriers(
                        scheme.schedules(),
                        manifests[slot].clone(),
                        carriers_profiles[slot],
                        std::slice::from_ref(&other),
                        GroupContext::explicit(&carriers_profiles[slot]),
                    )
                    .unwrap()
                    .committed_group;
                claims[slot] = claim_at(manifests[slot].descriptor(), &other, slot as u128 * 7);
            }
            Attack::FalseValue(slot) => {
                let mut value = *claims[slot].value();
                value[0] ^= 1;
                claims[slot] = BinaryWordClaim::new(
                    manifests[slot].descriptor(),
                    *claims[slot].polynomial(),
                    claims[slot].point().to_vec(),
                    value,
                )
                .unwrap();
            }
            Attack::FlippedByte(per_mille) => {
                let position = proof.len() * per_mille / 1000;
                proof[position] ^= 0x40;
            }
            Attack::FlippedEvery(stride) => {
                for position in (0..proof.len()).step_by(stride) {
                    let mut flipped = proof.clone();
                    flipped[position] ^= 0x40;
                    assert!(
                        verify(&commitments, &claims, &flipped).is_err(),
                        "a flipped byte at {position} of {} was accepted",
                        proof.len()
                    );
                }
                continue;
            }
            Attack::DuplicatedSlot => {
                commitments[0] = commitments[1].clone();
                claims[0] = claims[1].clone();
            }
            Attack::DroppedSlot(slot) => {
                commitments.remove(slot);
                claims.remove(slot);
            }
            Attack::Truncated => {
                proof.pop();
            }
            Attack::Extended => proof.push(0),
        }
        assert!(
            verify(&commitments, &claims, &proof).is_err(),
            "{attack:?} was accepted"
        );
    }
    // A false claim on any slot: the prover refuses to prove it.
    for slot in 0..shapes.len() {
        let mut value = *claims[slot].value();
        value[1] ^= 1;
        let mut false_claims = claims.clone();
        false_claims[slot] = BinaryWordClaim::new(
            manifests[slot].descriptor(),
            *claims[slot].polynomial(),
            claims[slot].point().to_vec(),
            value,
        )
        .unwrap();
        let groups = commitments
            .iter()
            .zip(&false_claims)
            .map(|(commitment, claim)| {
                PolynomialGroupClaims::<F, _>::new_binary(commitment.clone(), claim.clone())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let data = selected_prover_data::<BinaryTestSuffix>(
            OpeningClaims::from_groups(groups).unwrap(),
            handles.clone(),
            scheme.schedules(),
        );
        assert!(
            prove(data).is_err(),
            "a false claim on slot {slot} was proved"
        );
    }
    proof
}

const ATTACKS: &[Attack] = &[
    Attack::ForgedCommitment(0),
    Attack::ForgedCommitment(1),
    Attack::SwappedSlots,
    Attack::MixedSlot(0),
    Attack::MixedSlot(1),
    Attack::FalseValue(0),
    Attack::FalseValue(1),
    Attack::FlippedByte(1),
    Attack::FlippedByte(250),
    Attack::FlippedByte(500),
    Attack::FlippedByte(990),
    Attack::FlippedEvery(1024),
    Attack::DuplicatedSlot,
    Attack::DroppedSlot(0),
    Attack::DroppedSlot(1),
    Attack::Truncated,
    Attack::Extended,
];

#[test]
fn two_binary_slots_open_in_one_grouped_root() {
    init_rayon_pool();
    run_on_large_stack(|| {
        run_grouped(
            &[
                SlotShape {
                    carriers: 32,
                    columns: 2,
                    width: 128,
                    id: 30,
                },
                SlotShape {
                    carriers: 8,
                    columns: 2,
                    width: 128,
                    id: 29,
                },
            ],
            ATTACKS,
        );
    });
}

#[test]
fn three_binary_slots_of_three_sizes_open_in_one_grouped_root() {
    init_rayon_pool();
    run_on_large_stack(|| {
        run_grouped(
            &[
                SlotShape {
                    carriers: 16,
                    columns: 2,
                    width: 1,
                    id: 30,
                },
                SlotShape {
                    carriers: 8,
                    columns: 2,
                    width: 1,
                    id: 31,
                },
                SlotShape {
                    carriers: 32,
                    columns: 2,
                    width: 1,
                    id: 29,
                },
            ],
            &[
                Attack::ForgedCommitment(2),
                Attack::MixedSlot(1),
                Attack::FalseValue(2),
            ],
        );
    });
}

#[test]
fn grouped_proofs_are_deterministic() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let shapes = [
            SlotShape {
                carriers: 32,
                columns: 2,
                width: 128,
                id: 30,
            },
            SlotShape {
                carriers: 8,
                columns: 2,
                width: 128,
                id: 29,
            },
        ];
        assert_eq!(run_grouped(&shapes, &[]), run_grouped(&shapes, &[]));
    });
}

#[allow(dead_code)]
fn unused(_: BinaryField162) {}
