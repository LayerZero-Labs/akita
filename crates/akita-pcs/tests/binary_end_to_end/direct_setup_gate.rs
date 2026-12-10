//! The gate of a binary root's direct setup transition.
//!
//! The claims' plan function audits a row whose first successor has no setup
//! prefix, before the prover or the verifier binds the instance descriptor:
//! the root must be one the direct setup transition admits (the 64-bit
//! profile, no ordinary source), and the row must agree with the live span of
//! the claims' own witness plan. Under the row that passes, the prover and
//! the verifier run the direct setup transition; its round trip and its
//! refusals are in `direct_setup_round_trip`.
use super::p64::{p64_catalog, BinaryTestSuffix64, RootConfig};
use super::*;
use akita_cpu_backend::{AkitaProverSetup, CommitmentHandle};
use akita_params::{
    CommittedGroupParams, FoldSchedule, GrindingPlan, GroupCommitPhaseParams, SetupContributionMode,
};
use akita_planner::native_root::{
    find_direct_setup_native_root_frontier, DirectSetupLimits, NativeRootTransition,
};
use akita_schedules::ValidatedScheduleCatalog;
use akita_types::binary::{
    BinaryRootWitnessPlan, PrimeClaimValue, PrimeGroupClaim, PrimePlaneClaim,
};
use akita_types::AkitaVerifierSetup;
use akita_verifier::AkitaVerifier;
use jolt_field::{CanonicalEncoding, ExtField};

const DOMAIN: &[u8] = b"binary-root-direct-setup-gate";
/// The row audit's refusal of a root output that is not the claims' live span.
const ROOT_OUTPUT: &str = "trusted geometry: root output length";
/// The audit's refusal of a root on another field profile than the 64-bit one.
const NOT_THE_64_BIT_PROFILE: &str =
    "admits only a 64-bit root with no ordinary source: field profile";

/// The live span of the root of [`PLANNED`] on the 64-bit profile, in cells.
///
/// A digit of a ring coefficient takes 1,024 cells and a digit of a scalar
/// 256. With 64 ring rows, 128 columns, A rank 3 and two prime planes, the
/// plan's segments are: response `64 * 4 * 1024`, image `128 * 3 * 8 * 1024`,
/// U `128 * 256`, the two carries `(9 + 6) * 256`, prime planes
/// `2 * 128 * 22 * 256` and quotient `3 * 10 * 1024`.
const PLANNED_CELLS: usize = 4_916_992;

pub(super) fn carrier_key() -> ScheduleLookupKey {
    ScheduleLookupKey::single(PolynomialGroupLayout::singleton(23))
}

/// One polynomial of 128-bit words, and whether its claims read it at a
/// prime point as well as at the word point.
#[derive(Clone, Copy)]
pub(super) struct Source {
    carriers: usize,
    columns: usize,
    prime: bool,
}

/// Eight words in two columns under the word claim alone. No schedule with a
/// recursive fold is planned at the live span of its root.
const SMALL: Source = Source {
    carriers: 8,
    columns: 2,
    prime: false,
};

/// `2^15` words of 128 bits in 128 columns, with one prime claim. At the live
/// span of its root the frontier holds a row that the rule selects. The
/// live span of a root reads the carriers and the columns of its source and
/// not the width of a word.
pub(super) const PLANNED: Source = Source {
    carriers: 1 << 15,
    columns: 128,
    prime: true,
};

/// [`PLANNED`] under the word claim alone: a root without prime planes, whose
/// live span is shorter by the prime segment.
pub(super) const PLANNED_WORD_ONLY: Source = Source {
    prime: false,
    ..PLANNED
};

impl Source {
    /// `prime_plane::WORDS`, repeated with the repetition mixed into each word.
    fn words(self) -> Vec<u128> {
        (0..self.carriers)
            .map(|carrier| {
                let repetition = (carrier / 8) as u128;
                prime_plane::WORDS[carrier % 8]
                    ^ repetition.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835)
            })
            .collect()
    }

    /// Prime planes of the root on `field`: one per base coordinate of the
    /// prime value.
    pub(super) fn planes(self, field: BinaryFieldProfile) -> usize {
        usize::from(self.prime) * field.extension_degree()
    }
}

/// The manifest under `carrier` of `shape`.
pub(super) fn source_manifest(
    field: BinaryFieldProfile,
    carrier: &GroupCommitPhaseParams,
    shape: Source,
) -> BinaryCommittedGroupManifest {
    let (carriers, columns) = (shape.carriers, shape.columns);
    let index = BinaryIndexMap::new(128, carriers, carriers, columns).unwrap();
    let descriptor = BinarySourceDescriptor::new(
        index.clone(),
        vec![[29; 32]],
        BinaryCommittedGroupManifest::profiles_for_field(&index, 1, 0, field).unwrap(),
    )
    .unwrap();
    BinaryCommittedGroupManifest::with_field_profile(descriptor, 0, carrier, field).unwrap()
}

/// The value of the polynomial of `words` at a fixed point of the challenge
/// field, read from the words: eight coefficient coordinates, then the
/// carrier's, low bit first.
fn prime_claim<Cfg: RootConfig>(words: &[u128]) -> PrimeGroupClaim {
    let (zero, one) = (Cfg::ExtField::zero(), Cfg::ExtField::one());
    let arity = 8 + words.len().trailing_zeros();
    let point = (0..u128::from(arity))
        .map(|axis| {
            let base = [19 + 7 * axis, 5 + 3 * axis];
            Cfg::ExtField::from_base_fn(|c| Cfg::Field::from_u128(base[c]))
        })
        .collect::<Vec<_>>();
    // The weight of each coefficient of a carrier, then one value per carrier.
    let mut bits = vec![one];
    for &x in &point[..8] {
        let high = bits.iter().map(|&weight| weight * x).collect::<Vec<_>>();
        for weight in &mut bits {
            *weight *= one - x;
        }
        bits.extend(high);
    }
    let mut values = words
        .iter()
        .map(|&word| {
            let coefficients = bits.iter().take(128).enumerate();
            coefficients.fold(zero, |sum, (bit, &weight)| {
                if (word >> bit) & 1 == 0 {
                    sum
                } else {
                    sum + weight
                }
            })
        })
        .collect::<Vec<_>>();
    for &x in &point[8..] {
        values = values
            .chunks_exact(2)
            .map(|pair| pair[0] + x * (pair[1] - pair[0]))
            .collect();
    }
    let coordinates = |value: Cfg::ExtField| -> PrimeClaimValue {
        let c = (0..<Cfg::ExtField as ExtField<Cfg::Field>>::DEGREE)
            .map(|i| value.base_coefficient(i).to_u128_checked().unwrap())
            .collect::<Vec<_>>();
        match *c.as_slice() {
            [base] => base.into(),
            [c0, c1] => [c0, c1].into(),
            _ => unreachable!("binary roots use degree one or two"),
        }
    };
    PrimeGroupClaim {
        point: point.into_iter().map(coordinates).collect(),
        evaluations: vec![PrimePlaneClaim {
            polynomial: 0,
            value: coordinates(values[0]),
        }],
    }
}

/// The prover's prepared setup prefixes over the CPU backend's handles.
pub(super) type Prefixes<Cfg> = akita_prover::SetupPrefixProverRegistry<
    <Cfg as CommitmentConfig>::Field,
    CommitmentHandle<<Cfg as CommitmentConfig>::Field, <Cfg as CommitmentConfig>::ExtField>,
>;

/// A source committed under the 23-variable row of a catalog, with the
/// claims of its word reading and, where its shape has one, its prime
/// reading.
pub(super) struct Committed<Cfg: RootConfig> {
    pub(super) scheme: AkitaCommitmentScheme<Cfg>,
    pub(super) setup: AkitaProverSetup<Cfg::Field>,
    pub(super) backend: CpuBackend<Cfg::Field, Cfg::ExtField>,
    pub(super) manifest: BinaryCommittedGroupManifest,
    pub(super) claims: OpeningClaims<'static, Cfg::ExtField, CommittedGroup<Cfg::Field>>,
    handle: CommitmentHandle<Cfg::Field, Cfg::ExtField>,
}

/// Commit the source of `shape` under the 23-variable row of `catalog`, with
/// the setup the catalog asks for.
pub(super) fn commit_under<Cfg: RootConfig>(
    field: BinaryFieldProfile,
    catalog: TrustedScheduleCatalog<Cfg>,
    shape: Source,
) -> Committed<Cfg> {
    let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
    let setup = scheme.setup_prover(23, 1).unwrap();
    commit_with(field, scheme, setup, shape)
}

/// Commit the source of `shape` under the 23-variable row of `scheme`'s
/// catalog, with `setup`.
pub(super) fn commit_with<Cfg: RootConfig>(
    field: BinaryFieldProfile,
    scheme: AkitaCommitmentScheme<Cfg>,
    setup: AkitaProverSetup<Cfg::Field>,
    shape: Source,
) -> Committed<Cfg> {
    let carrier = scheme
        .schedules()
        .resolve_key(&carrier_key())
        .unwrap()
        .profiles()
        .final_group;
    let backend = CpuBackend::<Cfg::Field, Cfg::ExtField>::new(setup.expanded.clone()).unwrap();
    let manifest = source_manifest(field, &carrier, shape);
    let words = shape.words();
    let word = honest_claim(manifest.descriptor(), &words);
    let prime = shape.prime.then(|| prime_claim::<Cfg>(&words));
    let source = backend
        .import_binary_source(manifest.clone(), carrier, vec![words])
        .unwrap();
    let committed = backend
        .commit(
            scheme.schedules(),
            &source,
            GroupContext::explicit(&carrier),
        )
        .unwrap();
    let owned = PolynomialGroupClaims::<Cfg::ExtField, _>::new_binary_planes(
        committed.committed_group,
        word,
        prime,
    );
    let claims = OpeningClaims::from_groups(vec![owned.unwrap()]).unwrap();
    Committed {
        scheme,
        setup,
        backend,
        manifest,
        claims,
        handle: committed.private_handle,
    }
}

impl<Cfg: RootConfig> Committed<Cfg> {
    /// Prove the claims under the catalog's row, in a fresh channel.
    ///
    /// The thread's transcript events and proof ranges are cleared before the
    /// prover's first event, so afterwards they are this proof's. The
    /// instance descriptor is the first event of either side: an error with
    /// no event was returned before anything was absorbed.
    pub(super) fn prove(&self, prefixes: &Prefixes<Cfg>) -> Result<Vec<u8>, AkitaError> {
        let schedules = self.scheme.schedules();
        let data =
            selected_prover_data::<Cfg>(self.claims.clone(), vec![self.handle.clone()], schedules);
        let resolved = schedules.resolve_selection(data.selection()).unwrap();
        let levels = resolved.schedule().num_fold_levels();
        let mut registry = akita_prover::BackendRegistry::<Cfg>::new().unwrap();
        let root = registry.register(&self.backend, prefixes).unwrap();
        let mut route = akita_prover::FixedFoldRoute::new(vec![root; levels]);
        let mut channel = new_prover_channel(DOMAIN);
        akita_transcript::clear_thread_events();
        akita_prover::batched_prove_embedded::<Cfg, _>(
            self.setup.expanded.descriptor(),
            schedules,
            &registry,
            data,
            &mut channel,
            BasisMode::Lagrange,
            &mut route,
        )?;
        akita_transcript::finish_proof_ranges(&channel);
        Ok(channel.narg_string().to_vec())
    }

    /// The verifier setup of this side with no prepared typed prefix.
    pub(super) fn verifier_setup(&self) -> AkitaVerifierSetup<Cfg::Field> {
        self.scheme.setup_verifier(&self.setup).unwrap()
    }

    /// Replay `proof` of the claims with `verifier`, through the end of the
    /// proof. The thread's transcript events are cleared before the
    /// verifier's first event.
    pub(super) fn verify_with(
        &self,
        verifier: &AkitaVerifier<Cfg>,
        proof: &[u8],
    ) -> Result<(), AkitaError> {
        let group = &self.claims.groups()[0];
        let commitment = group.commitment();
        let borrowed = group.map_commitment(|_| commitment);
        let statement = selected_statement::<Cfg>(
            OpeningClaims::from_groups(vec![borrowed]).unwrap(),
            self.scheme.schedules(),
        );
        let mut replay = new_verifier_channel(DOMAIN, proof);
        akita_transcript::clear_thread_events();
        verifier
            .batched_verify_embedded(
                &mut replay,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?
            .check_eof(replay)
            .map(|_| ())
    }

    /// [`Self::verify_with`] a fresh verifier over `setup`.
    pub(super) fn verify(
        &self,
        setup: AkitaVerifierSetup<Cfg::Field>,
        proof: &[u8],
    ) -> Result<(), AkitaError> {
        self.verify_with(&self.scheme.verifier(setup).unwrap(), proof)
    }
}

/// The live span of the root of `shape` on the 64-bit profile, read from the
/// witness plan of its claims.
pub(super) fn live_span(shape: Source) -> usize {
    let field = BinaryFieldProfile::P64;
    let ordinary = p64_catalog();
    let seed = ordinary.resolve_key(&carrier_key()).unwrap();
    let manifest = source_manifest(field, &seed.profiles().final_group, shape);
    let plan = BinaryRootWitnessPlan::for_profile(
        manifest.descriptor(),
        manifest.a_rank(),
        128,
        field,
        shape.planes(field),
    )
    .unwrap();
    plan.repacking().live_len()
}

/// The row the rule selects on the direct setup frontier at the live span of
/// `shape`'s root on the 64-bit profile, and the catalog that admits it as
/// the direct setup row of that span.
///
/// The search reads the shape through its live span alone, so the result is
/// kept once per live span.
pub(super) fn direct_setup_catalog(
    shape: Source,
) -> (TrustedScheduleCatalog<BinaryTestSuffix64>, FoldSchedule) {
    type Selected = (TrustedScheduleCatalog<BinaryTestSuffix64>, FoldSchedule);
    static CATALOGS: std::sync::LazyLock<
        std::sync::Mutex<std::collections::BTreeMap<usize, Selected>>,
    > = std::sync::LazyLock::new(Default::default);
    let cells = live_span(shape);
    let mut catalogs = CATALOGS.lock().unwrap();
    if let Some(selected) = catalogs.get(&cells) {
        return selected.clone();
    }
    let ordinary = p64_catalog();
    let policy = ordinary.catalog().policy();
    let seed = ordinary.resolve_key(&carrier_key()).unwrap();
    let transition = NativeRootTransition::new_direct_setup(cells, 3).unwrap();
    let frontier = find_direct_setup_native_root_frontier(
        seed,
        transition,
        policy,
        BinaryTestSuffix64::ring_challenge_config,
    )
    .unwrap();
    // The work step limit is the least one under which the rule selects a
    // row: the least largest work step among the rows it admits without one.
    let unbounded = DirectSetupLimits {
        max_suffix_setup_field_elements: usize::MAX,
        max_work_bits: u8::MAX,
    };
    let max_work_bits = frontier
        .select(unbounded)
        .admitted()
        .filter_map(|rank| frontier.rows()[rank].audit.as_ref().ok())
        .map(|step| step.bits)
        .min()
        .unwrap_or(u8::MAX);
    let selection = frontier.select(DirectSetupLimits {
        max_work_bits,
        ..unbounded
    });
    let rank = selection.selected().unwrap_or_else(|| {
        let verdicts = &selection.verdicts;
        panic!("the frontier holds no direct setup row at {cells} cells: {verdicts:?}")
    });
    let schedule = frontier.rows()[rank].schedule.clone();
    let native = ValidatedScheduleCatalog::try_new_native_root(
        BinaryTestSuffix64::schedule_family_name(),
        [],
        [(seed.profiles().clone(), schedule.clone(), transition)],
        policy,
        BinaryTestSuffix64::ring_challenge_config,
    )
    .unwrap();
    let catalog =
        TrustedScheduleCatalog::new(native, ChunkedWitnessCfg::default_non_chunked()).unwrap();
    catalogs.insert(cells, (catalog.clone(), schedule.clone()));
    (catalog, schedule)
}

/// What the grouped prover and the grouped verifier return for the claims of
/// a committed source that both refuse.
struct Refused {
    /// The prover's error, and the transcript events it recorded before it.
    prover: (AkitaError, usize),
    /// The verifier's error on an empty proof, and its transcript events.
    verifier: (AkitaError, usize),
}

/// Commit the source of `shape` under the 23-variable row of `catalog`, then
/// prove its claims and verify an empty proof of them under that row. Both
/// must fail.
fn refused_under<Cfg: RootConfig>(
    field: BinaryFieldProfile,
    catalog: TrustedScheduleCatalog<Cfg>,
    shape: Source,
) -> Refused {
    let committed = commit_under::<Cfg>(field, catalog, shape);
    let error = committed.prove(&Prefixes::<Cfg>::default()).unwrap_err();
    let prover = (error, akita_transcript::thread_events().len());
    let error = committed
        .verify(committed.verifier_setup(), &[])
        .unwrap_err();
    let verifier = (error, akita_transcript::thread_events().len());
    Refused { prover, verifier }
}

/// Both sides were refused by the audit for `condition`, with nothing
/// absorbed.
fn assert_refused_by_the_audit(refused: &Refused, condition: &str) {
    for (error, events) in [&refused.prover, &refused.verifier] {
        assert!(
            matches!(error, AkitaError::InvalidSetup(message) if message.contains(condition)),
            "{condition}: {error}"
        );
        assert_eq!(*events, 0, "{error}");
    }
}

/// The root is on the 128-bit profile, which the direct setup transition
/// does not admit: the audit refuses it for that, before it reads the row.
#[test]
fn plan_function_refuses_an_ordinary_stored_row_without_a_setup_prefix_before_any_absorb() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let catalog = test_catalog();
        let row = catalog.resolve_key(&carrier_key()).unwrap();
        assert_eq!(
            row.schedule().recursive_folds[0].predecessor_setup_contribution_mode(),
            SetupContributionMode::Direct
        );
        let refused = refused_under::<BinaryTestSuffix>(BinaryFieldProfile::P128, catalog, SMALL);
        assert_refused_by_the_audit(&refused, NOT_THE_64_BIT_PROFILE);
    });
}

/// The same row, admitted by the catalog as a direct setup row of its own
/// root output: catalog admission of a direct setup row does not admit the
/// direct setup transition for a 128-bit root.
#[test]
fn plan_function_refuses_an_admitted_direct_setup_row_under_a_128_bit_root() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let ordinary = test_catalog();
        let row = ordinary.resolve_key(&carrier_key()).unwrap();
        let schedule = row.schedule().clone();
        let cells = schedule.root.output_witness_len;
        let transition = NativeRootTransition::new_direct_setup(cells, 3).unwrap();
        let native = ValidatedScheduleCatalog::try_new_native_root(
            BinaryTestSuffix::schedule_family_name(),
            [],
            [(row.profiles().clone(), schedule, transition)],
            ordinary.catalog().policy(),
            BinaryTestSuffix::ring_challenge_config,
        )
        .unwrap();
        let catalog =
            TrustedScheduleCatalog::new(native, ChunkedWitnessCfg::default_non_chunked()).unwrap();
        let refused = refused_under::<BinaryTestSuffix>(BinaryFieldProfile::P128, catalog, SMALL);
        assert_refused_by_the_audit(&refused, NOT_THE_64_BIT_PROFILE);
    });
}

/// The row is the frontier's selected row at the live span of [`PLANNED`],
/// and the claims are those of a source committed with that geometry. The
/// claims of [`SMALL`], an admitted root of another live span, are refused
/// under the same row: the gate measures the row against the claims, not
/// against what the catalog was told.
#[test]
fn well_formed_direct_setup_row_passes_the_plan_function_and_the_verifier_entry() {
    init_rayon_pool();
    run_on_large_stack(|| {
        let field = BinaryFieldProfile::P64;
        assert_eq!(live_span(PLANNED), PLANNED_CELLS);
        let (catalog, schedule) = direct_setup_catalog(PLANNED);
        let small = refused_under::<BinaryTestSuffix64>(field, catalog.clone(), SMALL);
        assert_refused_by_the_audit(&small, ROOT_OUTPUT);
        let planned = commit_under::<BinaryTestSuffix64>(field, catalog, PLANNED);

        // The plan function alone, on the row and on changed copies of it.
        let empty = GrindingPlan::new(Vec::new(), field.challenge_order().unwrap()).unwrap();
        let plan_of = |row: &FoldSchedule| planned.claims.root_grinding_plan(empty.clone(), row);
        let mut other_span = schedule.clone();
        other_span.root.output_witness_len += 64;
        other_span.recursive_folds[0].input_witness_len += 64;
        let mut moved_input = schedule.clone();
        moved_input.recursive_folds[0].input_witness_len += 64;
        let mut base_sixteen = schedule.clone();
        let own = base_sixteen.recursive_folds[0].params.own_group_mut();
        own.profile.inner.digits.log_basis = 4;
        // The successor's own group a second time, as a group it adopts.
        let successor = &schedule.recursive_folds[0].params;
        let mut groups = successor.groups().to_vec();
        let own = groups[0];
        groups.insert(0, own);
        let mut adopting = schedule.clone();
        adopting.recursive_folds[0].params = CommittedGroupParams::try_new(
            groups,
            successor.open_matrix,
            successor.payload_mode,
            successor.ring_relation_mode,
            successor.source_encoding,
            successor.witness_chunk,
        )
        .unwrap();
        for (changed, condition) in [
            (other_span, ROOT_OUTPUT),
            (moved_input, "ownership geometry: input length"),
            (base_sixteen, "ownership geometry: digit basis"),
            (adopting, "ownership geometry: adopted group"),
        ] {
            let error = plan_of(&changed).unwrap_err();
            assert!(
                matches!(&error, AkitaError::InvalidSetup(message) if message.contains(condition)),
                "{condition}: {error}"
            );
        }
        plan_of(&schedule).unwrap();

        // Under the row itself the verifier passes the plan function and
        // binds the instance descriptor. Its entry audits the row, takes the
        // direct transition and fails at the first message of the empty
        // proof.
        let error = planned.verify(planned.verifier_setup(), &[]).unwrap_err();
        assert!(matches!(error, AkitaError::InvalidProof), "{error}");
        let events = akita_transcript::thread_events().len();
        assert!(events > 0);
    });
}
