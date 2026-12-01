//! The binary root's direct setup transition through the grouped prover and
//! the grouped verifier, on the 64-bit profile.
//!
//! The direct row is the one the rule selects on the direct setup frontier at
//! the live span of the root of `PLANNED`: one polynomial of `2^15` words of
//! 128 bits in 128 columns, with one prime claim. The typed row of the
//! same root is planned from the same carrier at the same live span, with the
//! typed prefix of the same claims. Where a test holds both rows, both sides
//! use one setup, so one commitment and one statement meet both rows and the
//! two instances differ in the row alone. The refusals come before the round
//! trips.
//!
//! No test here reads a challenge of a proof: the grouped entry points expose
//! none. That the value the verifier computes is the setup contribution the
//! prover's Stage 2 ran on is shown by acceptance alone: the root's final
//! check multiplies that value by the Stage 2 witness evaluation, which the
//! round trip requires to be nonzero.
use super::direct_setup_gate::{
    carrier_key, commit_under, commit_with, direct_setup_catalog, live_span, source_manifest,
    Committed, Prefixes, Source, PLANNED, PLANNED_WORD_ONLY,
};
use super::p64::{p64_catalog, BinaryTestSuffix64};
use super::*;
use akita_config::SetupRequirements;
use akita_cpu_backend::AkitaProverSetup;
use akita_params::{FoldSchedule, SetupContributionMode, SumcheckProtocol};
use akita_planner::native_root::{find_native_root_schedule, NativeRootTransition};
use akita_schedules::ValidatedScheduleCatalog;
use akita_transcript::{
    ProofMessageRange, ProtocolMessageKind, ProtocolSiteId, SITE_FAMILY_STAGE2, SITE_FAMILY_STAGE3,
    SITE_FAMILY_SUMCHECK,
};
use akita_types::{
    derive_public_matrix_prefix, AkitaExpandedSetup, AkitaSetupDescriptor, AkitaSetupSeed,
    AkitaVerifierSetup,
};
use std::collections::BTreeSet;

type Cfg = BinaryTestSuffix64;
type Base = <Cfg as CommitmentConfig>::Field;

const FIELD: BinaryFieldProfile = BinaryFieldProfile::P64;

/// A typed row for the root of `shape`: planned from the direct row's carrier
/// at the same live span, with the typed prefix of the same claims.
fn typed_setup_catalog(shape: Source) -> TrustedScheduleCatalog<Cfg> {
    let ordinary = p64_catalog();
    let policy = ordinary.catalog().policy();
    let seed = ordinary.resolve_key(&carrier_key()).unwrap();
    let manifest = source_manifest(FIELD, &seed.profiles().final_group, shape);
    let prefix = BinaryTypedPrefix::new(&manifest, shape.planes(FIELD), 128).unwrap();
    let transition = NativeRootTransition::new(live_span(shape), 3, prefix.natural_len).unwrap();
    let schedule =
        find_native_root_schedule(seed, transition, policy, Cfg::ring_challenge_config).unwrap();
    let native = ValidatedScheduleCatalog::try_new_native_root(
        Cfg::schedule_family_name(),
        [],
        [(seed.profiles().clone(), schedule, transition)],
        policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(native, ChunkedWitnessCfg::default_non_chunked()).unwrap()
}

/// A source committed under a typed row, with what the typed setup transition
/// needs besides the row: the prover's prepared prefixes and the verifier
/// setup that holds the typed prefix.
struct TypedSide {
    committed: Committed<Cfg>,
    prefixes: Prefixes<Cfg>,
    verifier_setup: AkitaVerifierSetup<Base>,
}

/// One prover setup for the typed row and the direct row of a root.
///
/// `setup_prover` refuses a catalog that holds the typed row of a native
/// root: it recomputes every prefix slot from an ordinary producer, and the
/// first slot of such a row has the length of the typed prefix. The matrix
/// is sized here instead: what `setup_prover` asks for the direct row, and
/// every matrix and prefix slot of the typed row. The direct row consumes no
/// prefix slot, and the typed side prepares its own.
fn shared_setup(
    typed: &TrustedScheduleCatalog<Cfg>,
    direct: &TrustedScheduleCatalog<Cfg>,
) -> AkitaProverSetup<Base> {
    let requirements = SetupRequirements::from_catalog::<Cfg>(direct, 23, 1).unwrap();
    assert!(requirements.prefix_slot_ids().is_empty());
    let mut cells = requirements.matrix_capacity().num_field_elements;
    for row in typed.catalog().rows() {
        let needed = akita_params::setup_matrix_capacity_for_schedule(row.schedule()).unwrap();
        cells = cells.max(needed.num_field_elements);
    }
    let capacity = akita_params::SetupMatrixCapacity {
        num_field_elements: cells,
    };
    AkitaProverSetup::generate_with_capacity(23, 1, capacity).unwrap()
}

/// Commit the source of `shape` under the typed row of `catalog` with
/// `setup`, and prepare the prefixes of that row.
fn typed_side(
    catalog: TrustedScheduleCatalog<Cfg>,
    setup: AkitaProverSetup<Base>,
    shape: Source,
) -> TypedSide {
    let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
    let mut committed = commit_with(FIELD, scheme, setup, shape);
    let schedules = committed.scheme.schedules();
    let folds = &schedules
        .resolve_key(&carrier_key())
        .unwrap()
        .schedule()
        .recursive_folds;
    let first = folds[0].params.setup_prefix().unwrap().slot_id().unwrap();
    let later = folds
        .iter()
        .skip(1)
        .filter_map(|fold| fold.params.setup_prefix().and_then(|p| p.slot_id()))
        .collect::<Vec<_>>();
    let typed = BinaryTypedPrefix::new(
        &committed.manifest,
        shape.planes(FIELD),
        folds[0].params.d_a(),
    )
    .unwrap();
    let prefixes = committed
        .backend
        .prepare_binary_typed_prefixes(&committed.manifest, &typed, &first, &later)
        .unwrap();
    // The verifier setup is derived from the prover setup, which holds the
    // ordinary prefixes of the later folds.
    let slots = later.iter().cloned().collect::<BTreeSet<_>>();
    let slots = slots.into_iter().collect::<Vec<_>>();
    committed.setup.prefix_slots = committed.backend.export_setup_prefixes(&slots).unwrap();
    let verifier_setup = committed
        .backend
        .prepare_binary_typed_verifier_setup(
            &committed.verifier_setup(),
            &committed.manifest,
            &typed,
            &first,
            &prefixes.get(&first).unwrap().public,
        )
        .unwrap();
    TypedSide {
        committed,
        prefixes,
        verifier_setup,
    }
}

/// The catalog of the direct setup row of `shape`'s root, and that row.
fn direct_row(shape: Source) -> (TrustedScheduleCatalog<Cfg>, FoldSchedule) {
    let (catalog, schedule) = direct_setup_catalog(shape);
    assert_eq!(
        schedule.recursive_folds[0].predecessor_setup_contribution_mode(),
        SetupContributionMode::Direct
    );
    (catalog, schedule)
}

/// The source of `shape` committed under the direct setup row of its root,
/// and that row.
fn direct_side(shape: Source) -> (Committed<Cfg>, FoldSchedule) {
    let (catalog, schedule) = direct_row(shape);
    (commit_under::<Cfg>(FIELD, catalog, shape), schedule)
}

/// The source of `shape` under one setup, committed under the typed row of
/// its root and under the direct row.
fn row_pair(shape: Source) -> (TypedSide, Committed<Cfg>) {
    let typed_catalog = typed_setup_catalog(shape);
    let (direct_catalog, _) = direct_row(shape);
    let setup = shared_setup(&typed_catalog, &direct_catalog);
    let typed = typed_side(typed_catalog, setup.clone(), shape);
    let direct = AkitaCommitmentScheme::<Cfg>::new(direct_catalog);
    (typed, commit_with(FIELD, direct, setup, shape))
}

/// `setup` with its public matrix derived from another seed.
fn reseeded(setup: &AkitaProverSetup<Base>) -> AkitaProverSetup<Base> {
    let setup_seed = AkitaSetupSeed::shake256_paged_v1([0x5e; 32]);
    assert_ne!(setup_seed, setup.expanded.descriptor().setup_seed);
    let descriptor = AkitaSetupDescriptor {
        setup_seed: setup_seed.clone(),
        ..setup.expanded.descriptor().clone()
    };
    let matrix = derive_public_matrix_prefix::<Base>(descriptor.num_field_elements, &setup_seed);
    AkitaProverSetup {
        expanded: Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix),
        ),
        prefix_slots: akita_cpu_backend::SetupPrefixProverRegistry::new(setup_seed),
    }
}

/// The error of a fresh verifier over `setup` on `proof` of `side`'s claims,
/// which it must refuse without panicking.
fn refusal(
    side: &Committed<Cfg>,
    setup: &AkitaVerifierSetup<Base>,
    proof: &[u8],
    what: &str,
) -> AkitaError {
    let outcome = catch_unwind(AssertUnwindSafe(|| side.verify(setup.clone(), proof)));
    let outcome = outcome.unwrap_or_else(|_| panic!("{what}: the verifier panicked"));
    match outcome {
        Ok(()) => panic!("{what}: accepted"),
        Err(error) => error,
    }
}

/// A fresh verifier over `setup` must refuse `proof` of `side`'s claims
/// without panicking.
fn refuses(side: &Committed<Cfg>, setup: &AkitaVerifierSetup<Base>, proof: &[u8], what: &str) {
    let _ = refusal(side, setup, proof, what);
}

/// A fresh verifier over `setup` must refuse `proof` of `side`'s claims for
/// the proof's messages: it admits the row and the claims, binds the
/// instance descriptor, and then finds the proof invalid.
fn refuses_the_messages(
    side: &Committed<Cfg>,
    setup: &AkitaVerifierSetup<Base>,
    proof: &[u8],
    what: &str,
) {
    let error = refusal(side, setup, proof, what);
    let invalid = matches!(error, AkitaError::InvalidProof);
    assert!(invalid, "{what}: {error}");
    let events = akita_transcript::thread_events().len();
    assert!(events > 0, "{what}: refused before the descriptor");
}

fn site(range: &ProofMessageRange) -> ProtocolSiteId {
    ProtocolSiteId::from_bytes(range.context.site_id)
}

/// The recorded proof atoms of the root whose site satisfies `at`.
fn root_atoms(
    ranges: &[ProofMessageRange],
    at: impl Fn(ProtocolSiteId) -> bool,
) -> Vec<ProofMessageRange> {
    let atoms = ProtocolMessageKind::ProofAtoms as u32;
    let root = |range: &&ProofMessageRange| {
        range.context.kind == atoms && site(range).level == 0 && at(site(range))
    };
    ranges.iter().filter(root).copied().collect()
}

/// The Stage 3 messages of the root: its rounds, its claim and its prefix
/// evaluation.
fn root_stage3(ranges: &[ProofMessageRange]) -> Vec<ProofMessageRange> {
    root_atoms(ranges, |site| {
        site.family == SITE_FAMILY_STAGE3
            || (site.family == SITE_FAMILY_SUMCHECK
                && site.invocation == SumcheckProtocol::Stage3.tag())
    })
}

/// Rounds of the root's Stage 2 under `schedule`: the address bits of its
/// witness domain.
fn root_rounds(schedule: &FoldSchedule) -> usize {
    let dimension = schedule.recursive_folds[0].params.d_a();
    akita_params::witness_commitment_domain_len(schedule.root.output_witness_len, dimension)
        .unwrap()
        .trailing_zeros() as usize
}

/// Where a direct proof holds the messages that the refusals name.
struct RootMessages {
    d_payload: std::ops::Range<usize>,
    fold_response: ProofMessageRange,
    stage2_rounds: Vec<ProofMessageRange>,
    witness_evaluation: ProofMessageRange,
    /// The first message after the root's last.
    successor: ProofMessageRange,
}

impl RootMessages {
    /// Locate the messages in the recorded ranges of a direct proof whose
    /// root runs `rounds` Stage 2 rounds, and count them.
    fn of(ranges: &[ProofMessageRange], rounds: usize) -> Self {
        let d_payload = projection::d_payload(ranges);
        let nonce = ProtocolMessageKind::FoldResponseNonce as u32;
        let fold_response = ranges
            .iter()
            .copied()
            .find(|range| range.context.kind == nonce)
            .unwrap();
        assert_eq!(fold_response.start, d_payload.end);
        let stage2_rounds = root_atoms(ranges, |site| {
            site.family == SITE_FAMILY_SUMCHECK && site.invocation == SumcheckProtocol::Stage2.tag()
        });
        assert_eq!(stage2_rounds.len(), rounds);
        let evaluations = root_atoms(ranges, |site| {
            site.family == SITE_FAMILY_STAGE2 && site.stage == 1
        });
        assert_eq!(evaluations.len(), 1);
        let witness_evaluation = evaluations[0];
        let end = witness_evaluation.start + witness_evaluation.len;
        let successor = ranges
            .iter()
            .copied()
            .find(|range| range.start == end && range.len != 0)
            .unwrap();
        assert_eq!(site(&successor).level, 1, "{:?}", site(&successor));
        Self {
            d_payload,
            fold_response,
            stage2_rounds,
            witness_evaluation,
            successor,
        }
    }

    /// The first byte of each named message.
    fn named(&self) -> Vec<usize> {
        let mut offsets = vec![
            self.d_payload.start,
            self.fold_response.start,
            self.witness_evaluation.start,
            self.successor.start,
        ];
        offsets.extend(self.stage2_rounds.iter().map(|round| round.start));
        offsets
    }
}

/// One source, one setup and one statement under the typed row and under the
/// direct row of its root: a proof made under either row is refused under the
/// other for its messages, and accepted under its own. The typed proof holds
/// Stage 3 messages at the root and the direct proof holds none.
#[test]
fn direct_setup_proof_and_typed_proof_of_one_root_are_refused_under_the_other_row() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let (typed, direct) = row_pair(PLANNED);
        assert_eq!(
            typed.committed.claims.groups()[0].commitment(),
            direct.claims.groups()[0].commitment()
        );
        let typed_proof = typed.committed.prove(&typed.prefixes).unwrap();
        assert!(!root_stage3(&akita_transcript::thread_proof_ranges()).is_empty());
        let direct_proof = direct.prove(&Prefixes::<Cfg>::default()).unwrap();
        assert!(root_stage3(&akita_transcript::thread_proof_ranges()).is_empty());
        eprintln!(
            "direct setup: typed proof {} bytes, direct proof {} bytes",
            typed_proof.len(),
            direct_proof.len()
        );

        let direct_setup = direct.verifier_setup();
        refuses_the_messages(
            &direct,
            &direct_setup,
            &typed_proof,
            "a typed proof under the direct row",
        );
        refuses_the_messages(
            &typed.committed,
            &typed.verifier_setup,
            &direct_proof,
            "a direct proof under the typed row",
        );
        typed
            .committed
            .verify(typed.verifier_setup.clone(), &typed_proof)
            .unwrap();
        direct.verify(direct_setup, &direct_proof).unwrap();
    });
}

/// A direct proof with one changed bit in any message of its root or in its
/// successor's first message, with a byte removed, cut after its root, with
/// a byte appended, with bytes where a Stage 3 claim would stand, or made
/// under another setup seed, is refused. The proof itself is accepted.
#[test]
fn direct_setup_proof_with_a_changed_message_length_or_seed_is_refused() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let (direct, schedule) = direct_side(PLANNED);
        let proof = direct.prove(&Prefixes::<Cfg>::default()).unwrap();
        let ranges = akita_transcript::thread_proof_ranges();
        let rounds = root_rounds(&schedule);
        let messages = RootMessages::of(&ranges, rounds);
        let setup = direct.verifier_setup();

        // Every message of the root, and the successor's first.
        let changed = ranges
            .iter()
            .filter(|range| range.len != 0 && range.start <= messages.successor.start)
            .map(|range| (range.start, site(range)))
            .collect::<Vec<_>>();
        // Stage 1 and Stage 2 each send a message per round.
        assert!(changed.len() > 2 * rounds, "{}", changed.len());
        for offset in messages.named() {
            assert!(changed.iter().any(|(start, _)| *start == offset));
        }
        eprintln!("direct setup: {} messages changed", changed.len());
        for (offset, site) in changed {
            let mut altered = proof.clone();
            altered[offset] ^= 1;
            refuses(
                &direct,
                &setup,
                &altered,
                &format!("byte {offset} of {site:?}"),
            );
        }
        // The field switch opens the proof, and the terminal fold closes it.
        for offset in [0, proof.len() - 1] {
            let mut altered = proof.clone();
            altered[offset] ^= 1;
            refuses(&direct, &setup, &altered, &format!("byte {offset}"));
        }

        refuses(&direct, &setup, &proof[..proof.len() - 1], "a byte removed");
        let root_end = messages.successor.start;
        refuses(&direct, &setup, &proof[..root_end], "a root alone");
        let mut longer = proof.clone();
        longer.push(0);
        refuses(&direct, &setup, &longer, "a byte appended");
        let claimed = [&proof[..root_end], &[0; 16][..], &proof[root_end..]].concat();
        refuses(&direct, &setup, &claimed, "bytes after the root");

        // The same words, row and claims under a setup of another seed. Its
        // proof is refused for the first statement, and for its own statement
        // by a verifier of the first seed.
        let scheme = AkitaCommitmentScheme::<Cfg>::new(direct.scheme.schedules().clone());
        let other = commit_with(FIELD, scheme, reseeded(&direct.setup), PLANNED);
        let other_proof = other.prove(&Prefixes::<Cfg>::default()).unwrap();
        refuses(&direct, &setup, &other_proof, "a proof of another seed");
        refuses(&other, &setup, &other_proof, "a verifier of another seed");
        other.verify(other.verifier_setup(), &other_proof).unwrap();

        direct.verify(setup, &proof).unwrap();
    });
}

/// Prove the claims of `shape` under the direct setup row of its root and
/// verify the proof with a fresh verifier.
fn direct_round_trip(shape: Source) {
    let (direct, schedule) = direct_side(shape);
    let proof = direct.prove(&Prefixes::<Cfg>::default()).unwrap();
    let ranges = akita_transcript::thread_proof_ranges();
    let messages = RootMessages::of(&ranges, root_rounds(&schedule));
    assert!(root_stage3(&ranges).is_empty());
    // The final check reads the computed setup contribution only through its
    // product with this value.
    let evaluation = messages.witness_evaluation;
    let evaluation = &proof[evaluation.start..evaluation.start + evaluation.len];
    assert!(evaluation.iter().any(|&byte| byte != 0));
    direct.verify(direct.verifier_setup(), &proof).unwrap();
    eprintln!(
        "direct setup round trip, {} prime planes: {} bytes",
        shape.planes(FIELD),
        proof.len()
    );
}

#[test]
fn direct_setup_round_trip_with_prime_planes() {
    init_rayon_pool();
    run_on_large_stack(|| direct_round_trip(PLANNED));
}

#[test]
fn direct_setup_round_trip_without_prime_planes() {
    init_rayon_pool();
    run_on_large_stack(|| direct_round_trip(PLANNED_WORD_ONLY));
}
