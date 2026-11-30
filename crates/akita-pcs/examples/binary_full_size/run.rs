//! The measurement driver, generic over the root field's configuration.

use crate::config::BinaryRootConfig;
use crate::{catalog, claims, metrics, native_catalog};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_error::checked;
use akita_params::{BasisMode, CommittedGroupBatchProfile, SetupPrefixSlotId};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_transcript::{new_prover_channel, new_verifier_channel};
use akita_types::binary::{
    BinaryAReadGuard, BinaryCommittedGroupManifest, BinaryRootGeometry, BinaryTypedPrefix,
};
use akita_types::{
    AkitaVerifierSetup, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims,
};
use akita_verifier::SetupPolicy;
use jolt_field::{ExtField, Ring};
use jolt_transcript::BytesMsg;
use serde::{Deserialize, Serialize};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing_subscriber::prelude::*;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PROTOCOL: &[u8] = b"binary-source-full-size-v1";

#[derive(Serialize, Deserialize)]
struct Fixture {
    claims: claims::Claims,
    continuation: [u8; 32],
    contexts: Vec<(Vec<u8>, Vec<u8>)>,
}

pub(crate) fn main<C: BinaryRootConfig>() -> Result<()> {
    let mut log = 22usize;
    let mut shape = "binary-and-prime-claims".to_owned();
    let mut phase = "prove".to_owned();
    let mut directory = None;
    // The wide-column geometry is the geometry of record; `--geometry c256`
    // selects the c256 geometry under its own catalog identity, and the
    // `c256-dense` / `wide-c-dense-v1` labels store the root lanes in
    // interleaved runs under theirs; a `-a{rows}` suffix (`wide-c-v1-a4096`)
    // applies A per block of that many ring rows.
    let mut geometry =
        BinaryRootGeometry::from(akita_types::binary::BinaryRootColumnPolicy::WideColumnsV1);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().ok_or("missing argument value")?;
        match arg.as_str() {
            "--log-carriers" => log = value.parse()?,
            "--shape" => shape = value,
            "--phase" => phase = value,
            "--fixture" => directory = Some(PathBuf::from(value)),
            "--field" if value == C::NAME => {}
            "--geometry" => geometry = BinaryRootGeometry::from_label(&value)?,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    let (low, high) = akita_types::binary::BINARY_ROOT_LOG_CARRIERS;
    if !(log == 10 || (low..=high).contains(&log))
        || ![
            "binary-claim",
            "binary-and-prime-claims",
            "binary-and-prime-claims-plus-ordinary",
        ]
        .contains(&shape.as_str())
    {
        return Err("invalid measurement geometry".into());
    }
    let directory = directory.ok_or("missing --fixture directory")?;
    let timings = metrics::Timings::default();
    tracing_subscriber::registry().with(timings.clone()).init();
    let columns = claims::descriptor(log, C::FIELD, geometry)?
        .index_map()
        .columns();
    let name = C::NAME;
    println!("fixture field={name} log_carriers={log} shape={shape} geometry={} columns={columns} rank=3 dev_protocol={} security_claim=false", geometry.label(), akita_params::DEV_PROTOCOL);
    let outcome = match phase.as_str() {
        "prove" => prove::<C>(log, &shape, geometry, &directory, &timings),
        "verify" => verify::<C>(log, &shape, geometry, &directory, &timings),
        "plan" => native_catalog::plan_only::<C>(log, &shape, geometry, &directory),
        "price" => catalog::price_only::<C>(log, &shape, geometry),
        "catalog" => plan_native_catalog::<C>(log, &shape, geometry, &directory),
        "blocks" => plan_block_candidates::<C>(log, &shape, geometry, &directory),
        _ => Err("phase must be prove, verify, plan, price, catalog or blocks".into()),
    };
    timings.print(&phase);
    println!(
        "peak_rss phase={phase} bytes={} scope=isolated_process_including_cold_preparation",
        metrics::peak_rss()?
    );
    outcome
}

/// Plan (or reuse from `BINARY_SOURCE_CATALOG_CACHE`) the native catalog of a
/// size without committing or proving, and print its digest: the rows of
/// large sizes are planned and audited this way.
fn plan_native_catalog<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
    directory: &Path,
) -> Result<()> {
    let (catalog, _) = native_catalog::build::<C>(log, shape, geometry, directory)?;
    println!(
        "catalog_digest={}",
        metrics::hex(&catalog.catalog().catalog_digest())
    );
    Ok(())
}

/// Plan every A block candidate of a size (`BinaryRootGeometry::block_candidates`,
/// exactly the admitted widths), print its witness, prefix, suffix depth and
/// measured cost (`BINARY_A_BLOCK_COSTS`), and name the planner's choice
/// (`BinaryRootGeometry::planned`): the least measured prover time. Every
/// candidate has its own security evidence; the choice is a performance
/// decision only.
fn plan_block_candidates<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
    directory: &Path,
) -> Result<()> {
    for candidate in geometry.block_candidates(log)? {
        let (catalog, _) = native_catalog::build::<C>(log, shape, candidate, directory)?;
        let (physical, prefix, folds) = native_catalog::summary(directory)?;
        let columns = candidate.columns(log)?;
        let admission = candidate.admit(log, columns)?;
        let measured =
            akita_types::binary::BinaryABlockCost::measured(log, columns, admission.a_block_rows)
                .map_or("unmeasured".to_owned(), |cost| {
                    format!(
                        "prover_ms={} peak_rss_mib={}",
                        cost.prover_ms, cost.peak_rss_mib
                    )
                });
        println!(
            "block_candidate geometry={} a_block_rows={} blocks={} projection_bytes={} physical_cells={physical} prefix_cells={prefix} suffix_folds={folds} {measured} catalog_digest={}",
            candidate.label(),
            admission.a_block_rows,
            admission.a_blocks,
            admission.projection_bytes,
            metrics::hex(&catalog.catalog().catalog_digest())
        );
    }
    let choice = geometry.planned(log)?;
    println!(
        "block_choice geometry={} a_block_rows={}",
        choice.label(),
        choice.a_block_rows(log, choice.columns(log)?)?
    );
    Ok(())
}

fn prove<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
    directory: &Path,
    timings: &metrics::Timings,
) -> Result<()> {
    let (catalog, key) = {
        let _span = tracing::info_span!("catalog_planning").entered();
        native_catalog::build::<C>(log, shape, geometry, directory)?
    };
    println!(
        "catalog_digest={}",
        metrics::hex(&catalog.catalog().catalog_digest())
    );
    let scheme = AkitaCommitmentScheme::<C>::new(catalog);
    let selected = scheme.schedules().resolve_key(&key)?;
    let schedule = selected.schedule();
    let profiles = selected.profiles().clone();
    let carrier = profiles
        .precommitteds
        .first()
        .copied()
        .unwrap_or(profiles.final_group);
    println!("selected_schedule {schedule:#?}");
    let destination_dimension = schedule
        .recursive_folds
        .first()
        .ok_or("missing ordinary successor")?
        .params
        .d_a();
    let scheduled_domain = akita_params::witness_commitment_domain_len(
        schedule.root.output_witness_len,
        destination_dimension,
    )?;
    println!(
        "selected_witness scheduled_live_len={} scheduled_domain={scheduled_domain} suffix_recursive_folds={} total_fold_levels={}",
        schedule.root.output_witness_len,
        schedule.recursive_folds.len(),
        schedule.num_fold_levels()
    );
    let mut setup = {
        let _span = tracing::info_span!("cold_prover_setup").entered();
        let max_vars = carrier.group.num_vars().max(log);
        let max_polynomials = 1 + usize::from(shape == "binary-and-prime-claims-plus-ordinary");
        if log == native_catalog::SMOKE {
            scheme.setup_prover(max_vars, max_polynomials)?
        } else {
            // This trusted fixture prepares the typed root prefix explicitly.
            // Ordinary SetupRequirements intentionally only admits ordinary
            // producer footprints. Reuse the canonical matrix envelope for
            // every admitted row, including the optional ordinary producer.
            let mut capacity = akita_params::SetupMatrixCapacity::minimum();
            for row in scheme.schedules().catalog().rows() {
                capacity.num_field_elements = capacity.num_field_elements.max(
                    akita_params::setup_matrix_capacity_for_schedule(row.schedule())?
                        .num_field_elements,
                );
            }
            akita_cpu_backend::AkitaProverSetup::generate_with_capacity(
                max_vars,
                max_polynomials,
                capacity,
            )?
        }
    };
    let backend = Arc::new(CpuBackend::new(setup.expanded.clone())?);
    let descriptor = claims::descriptor(log, C::FIELD, geometry)?;
    let manifest = BinaryCommittedGroupManifest::with_field_profile(
        descriptor.clone(),
        0,
        &carrier,
        C::FIELD,
    )?;
    let count = checked::pow2(log).ok_or("carrier count overflow")?;
    // BINARY_SOURCE_LIVE_PER_512=478 keeps the first 478/512 of the carriers
    // and zeroes the rest, the shape of a downstream committed polynomial.
    let first_zero = match std::env::var_os("BINARY_SOURCE_LIVE_PER_512") {
        Some(live) => {
            let live: usize = live.to_str().ok_or("invalid live fraction")?.parse()?;
            if live > 512 {
                return Err("BINARY_SOURCE_LIVE_PER_512 exceeds 512".into());
            }
            let first_zero = checked::product([count, live]).ok_or("carrier count overflow")? / 512;
            println!("live_carriers={first_zero} of {count}");
            first_zero
        }
        None => count,
    };
    let source_words = || {
        let mut words = claims::words(count);
        words[first_zero..].fill(0);
        words
    };
    let words = source_words();
    let claims = {
        let _span = tracing::info_span!("fixture_claim_evaluation").entered();
        claims::evaluate::<C>(log, shape, &words)?
    };
    // With BINARY_SOURCE_CARRIERS=borrowed the backend commits carriers the
    // caller keeps (`commit_binary_carriers`) and keeps neither them nor A
    // (released after the commit) until the opening attaches the same
    // carriers again: a one-proof prover that proves its own statement
    // between its commit and its opening. The default, `owned`, imports them.
    // `between_commit_and_opening` reports the live heap after the commit,
    // the caller's carriers dropped in either mode.
    let borrowed = match std::env::var("BINARY_SOURCE_CARRIERS").as_deref() {
        Err(_) | Ok("owned") => false,
        Ok("borrowed") => true,
        Ok(_) => return Err("BINARY_SOURCE_CARRIERS must be owned or borrowed".into()),
    };
    // With BINARY_SOURCE_WARM_COMMIT set, the same words are committed again
    // by the same backend, as a long-lived prover commits each new proof's
    // source. That commitment reuses public setup derived by the first and
    // must reproduce it exactly; the first commitment is used for the proof.
    let warm = std::env::var_os("BINARY_SOURCE_WARM_COMMIT").map(|_| words.clone());
    let live_before = metrics::live_heap();
    let committed = if borrowed {
        let committed = {
            let _span = tracing::info_span!("binary_commit").entered();
            backend.commit_binary_carriers(
                scheme.schedules(),
                manifest.clone(),
                carrier,
                std::slice::from_ref(&words),
                GroupContext::explicit(&carrier),
            )?
        };
        drop(words);
        let cached = metrics::live_heap();
        {
            let _span = tracing::info_span!("binary_release_setup_caches").entered();
            backend.release_binary_setup_caches()?;
        }
        println!(
            "release_binary_setup_caches freed_bytes={}",
            cached as i128 - metrics::live_heap() as i128
        );
        committed
    } else {
        let _span = tracing::info_span!("binary_commit").entered();
        let source = backend.import_binary_source(manifest.clone(), carrier, vec![words])?;
        backend.commit(
            scheme.schedules(),
            &source,
            GroupContext::explicit(&carrier),
        )?
    };
    let live_between = metrics::live_heap();
    let carrier_bytes = checked::product([count, size_of::<u128>()]).ok_or("carrier bytes")?;
    println!(
        "between_commit_and_opening carriers={} live_heap_bytes={live_between} retained_by_commit_bytes={}",
        if borrowed { "borrowed" } else { "owned" },
        live_between as i128 - (live_before as i128 - carrier_bytes as i128),
    );
    if let Some(words) = warm {
        let again = {
            let _span = tracing::info_span!("binary_commit_warm").entered();
            let source = backend.import_binary_source(manifest.clone(), carrier, vec![words])?;
            backend.commit(
                scheme.schedules(),
                &source,
                GroupContext::explicit(&carrier),
            )?
        };
        if again.committed_group != committed.committed_group {
            return Err("warm commitment differs from the first commitment".into());
        }
        println!("warm_commit matches_first=true");
    }
    let mut commitments = vec![committed.committed_group];
    let mut handles = vec![committed.private_handle];
    if shape == "binary-and-prime-claims-plus-ordinary" {
        let _span = tracing::info_span!("ordinary_commit").entered();
        let ordinary_log = native_catalog::producer_vars(log);
        let ordinary_count = checked::pow2(ordinary_log).ok_or("ordinary count overflow")?;
        println!("ordinary_source coefficients={ordinary_count}");
        let coefficients = (0..ordinary_count)
            .map(|i| C::Field::from_u64((i & 1) as u64))
            .collect::<Vec<_>>();
        let source = backend.import_source(vec![DensePoly::from_field_evals(
            ordinary_log,
            coefficients,
        )?])?;
        let committed = backend.commit(
            scheme.schedules(),
            &source,
            GroupContext::explicit(&profiles.final_group),
        )?;
        commitments.push(committed.committed_group);
        handles.push(committed.private_handle);
    }
    let first = schedule
        .recursive_folds
        .first()
        .and_then(|fold| fold.params.setup_prefix())
        .and_then(|prefix| prefix.slot_id())
        .ok_or("missing typed prefix")?;
    let typed = BinaryTypedPrefix::new(
        &manifest,
        claims.prime()?.as_ref().map_or(0, |prime| {
            prime.evaluations.len() * C::FIELD.extension_degree()
        }),
        schedule.recursive_folds[0].params.d_a(),
    )?;
    let later = schedule
        .recursive_folds
        .iter()
        .skip(1)
        .filter_map(|fold| {
            fold.params
                .setup_prefix()
                .and_then(|prefix| prefix.slot_id())
        })
        .collect::<Vec<_>>();
    let prefixes = {
        let _span = tracing::info_span!("cold_prefix_preparation").entered();
        let prefixes = backend.prepare_binary_typed_prefixes(&manifest, &typed, &first, &later)?;
        let ordinary_ids = later
            .iter()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        setup.prefix_slots = backend.export_setup_prefixes(&ordinary_ids)?;
        prefixes
    };
    let verifier_setup = {
        let _span = tracing::info_span!("cold_verifier_setup").entered();
        let ordinary =
            scheme.setup_verifier_for_schedule(&setup, schedule, &profiles.opening_layout()?)?;
        backend.prepare_binary_typed_verifier_setup(
            &ordinary,
            &manifest,
            &typed,
            &first,
            &prefixes.get(&first).ok_or("missing prefix")?.public,
        )?
    };
    // This trusted, temporary fixture stores explicit contexts alongside setup
    // parts. It is not a supported setup artifact and is never read externally.
    let mut contexts = Vec::new();
    for (id, _) in verifier_setup.prefix_slots().iter() {
        if let Some(context) = verifier_setup.prefix_context(id) {
            let mut bytes = Vec::new();
            id.serialize_compressed(&mut bytes)?;
            contexts.push((bytes, context.to_vec()));
        }
    }
    let unscoped = AkitaVerifierSetup::from_parts(
        verifier_setup.expanded().clone(),
        verifier_setup.prefix_slots().clone(),
    )?;
    {
        let _span = tracing::info_span!("fixture_serialization").entered();
        let mut output = BufWriter::new(std::fs::File::create(directory.join("verifier.bin"))?);
        unscoped.serialize_compressed(&mut output)?;
        output.flush()?;
        let mut output = BufWriter::new(std::fs::File::create(directory.join("commitments.bin"))?);
        commitments.serialize_compressed(&mut output)?;
        output.flush()?;
    }
    // The borrowed carriers are read again for the opening, as the caller
    // packs them again.
    if borrowed {
        let words = {
            let _span = tracing::info_span!("caller_carriers_again").entered();
            source_words()
        };
        let _span = tracing::info_span!("attach_for_opening").entered();
        handles[0] = backend.attach_binary_carriers(&handles[0], std::slice::from_ref(&words))?;
    }
    // With BINARY_SOURCE_WARM_OPENING set, the same backend proves the same
    // claims a second time, as a long-lived prover opens each new proof with
    // its setup-derived caches filled. The spans of everything before it are
    // printed as phase `prove_cold`; the final `prove` spans cover only the
    // second opening, whose proof bytes must equal the first.
    let warm_handles = std::env::var_os("BINARY_SOURCE_WARM_OPENING").map(|_| handles.clone());
    let open = |handles, prover: &mut _| -> Result<()> {
        let groups = groups::<C>(log, &claims, &descriptor, &commitments)?;
        let data = SelectedProverOpeningData::from_committed_claims::<C>(
            OpeningClaims::from_groups(groups)?,
            handles,
            scheme.schedules(),
        )?;
        akita_transcript::clear_thread_events();
        let _span = tracing::info_span!("prove_complete_opening").entered();
        let mut registry = akita_prover::BackendRegistry::<C>::new()?;
        let root = registry.register(backend.as_ref(), &prefixes)?;
        let mut route = akita_prover::FixedFoldRoute::new(vec![root; schedule.num_fold_levels()]);
        akita_prover::batched_prove_embedded::<C, _>(
            setup.expanded.descriptor(),
            scheme.schedules(),
            &registry,
            data,
            prover,
            BasisMode::Lagrange,
            &mut route,
        )?;
        Ok(())
    };
    let mut prover = new_prover_channel(PROTOCOL);
    prover.public_message(&BytesMsg(b"application-prefix"));
    open(handles, &mut prover)?;
    akita_transcript::finish_proof_ranges(&prover);
    // The projection width comes from the root plan the prover and verifier
    // compile: twelve bytes, or thirteen for block rows above 2^28 carriers.
    let projection_bytes = if C::FIELD == akita_params::binary_setup::BinaryFieldProfile::P128 {
        akita_types::binary::BinaryRootWitnessPlan::for_profile(
            &descriptor,
            manifest.a_rank(),
            destination_dimension,
            C::FIELD,
            claims
                .prime()?
                .as_ref()
                .map_or(0, |prime| prime.evaluations.len()),
        )?
        .projection_bounds()
        .projection_bytes()
    } else {
        0
    };
    println!("root_projection bytes_per_message={projection_bytes}");
    metrics::proof(prover.narg_string(), log, C::FIELD, projection_bytes)?;
    std::fs::write(directory.join("proof.bin"), prover.narg_string())?;
    if let Some(handles) = warm_handles {
        timings.print("prove_cold");
        timings.clear();
        let mut again = new_prover_channel(PROTOCOL);
        again.public_message(&BytesMsg(b"application-prefix"));
        open(handles, &mut again)?;
        if again.narg_string() != prover.narg_string() {
            return Err("warm opening differs from the first opening".into());
        }
        println!("warm_opening matches_first=true");
    }
    prover.public_message(&BytesMsg(b"application-suffix"));
    let fixture = Fixture {
        claims,
        continuation: prover.verifier_message(),
        contexts,
    };
    std::fs::write(directory.join("claims.json"), serde_json::to_vec(&fixture)?)?;
    Ok(())
}

type Groups<C> = Vec<
    PolynomialGroupClaims<
        'static,
        <C as akita_config::CommitmentConfig>::ExtField,
        CommittedGroup<<C as akita_config::CommitmentConfig>::Field>,
    >,
>;

fn groups<C: BinaryRootConfig>(
    log: usize,
    claims: &claims::Claims,
    descriptor: &akita_types::binary::BinarySourceDescriptor,
    commitments: &[CommittedGroup<C::Field>],
) -> Result<Groups<C>> {
    let binary = commitments.first().ok_or("missing binary commitment")?;
    let mut groups = vec![PolynomialGroupClaims::new_binary_planes(
        binary.clone(),
        claims.word(descriptor)?,
        claims.prime()?,
    )?];
    if let Some(ordinary) = commitments.get(1) {
        // The MLE of the alternating ordinary source is its first coordinate.
        // P64 points also carry a nonzero u coordinate.
        let point = (0..native_catalog::producer_vars(log))
            .map(|axis| {
                C::ExtField::from_base_fn(|i| {
                    C::Field::from_u64([7 + axis as u64 * 11, 3 + axis as u64 * 5][i])
                })
            })
            .collect::<Vec<_>>();
        let value = *point.first().ok_or("empty ordinary point")?;
        groups.push(PolynomialGroupClaims::new(
            point,
            vec![value],
            ordinary.clone(),
        )?);
    }
    Ok(groups)
}

fn verify<C: BinaryRootConfig>(
    log: usize,
    shape: &str,
    geometry: BinaryRootGeometry,
    directory: &Path,
    timings: &metrics::Timings,
) -> Result<()> {
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(directory.join("claims.json"))?)?;
    let catalog = native_catalog::load::<C>(log, shape, geometry, directory)?;
    let scheme = AkitaCommitmentScheme::<C>::new(catalog);
    let mut setup = {
        let _span = tracing::info_span!("fixture_setup_deserialization").entered();
        AkitaVerifierSetup::<C::Field>::deserialize_compressed(
            BufReader::new(std::fs::File::open(directory.join("verifier.bin"))?),
            &(),
        )?
    };
    for (id, context) in fixture.contexts {
        setup = setup.with_prefix_context(
            SetupPrefixSlotId::deserialize_compressed(id.as_slice(), &())?,
            context,
        )?;
    }
    let verifier = scheme.verifier(setup)?;
    let commitments = Vec::<CommittedGroup<C::Field>>::deserialize_compressed(
        BufReader::new(std::fs::File::open(directory.join("commitments.bin"))?),
        &(),
    )?;
    let descriptor = claims::descriptor(log, C::FIELD, geometry)?;
    let proof = std::fs::read(directory.join("proof.bin"))?;
    let once = || -> Result<()> {
        let owned = groups::<C>(log, &fixture.claims, &descriptor, &commitments)?;
        let borrowed = owned
            .into_iter()
            .zip(&commitments)
            .map(|(group, commitment)| group.map_commitment(|_| commitment))
            .collect();
        let claims = OpeningClaims::from_groups(borrowed)?;
        let (final_group, precommitteds) = claims.groups().split_last().ok_or("empty statement")?;
        let profiles = CommittedGroupBatchProfile {
            final_group: *final_group.commitment().profile(),
            precommitteds: precommitteds
                .iter()
                .map(|g| *g.commitment().profile())
                .collect(),
        };
        let selection = scheme
            .schedules()
            .resolve_profiles(&profiles, 0)?
            .selection();
        let statement = GroupBatchStatement::new(selection, claims)?;
        let mut replay = new_verifier_channel(PROTOCOL, &proof);
        replay.public_message(&BytesMsg(b"application-prefix"));
        let guard = BinaryAReadGuard::forbid();
        let pending = {
            let _span = tracing::info_span!("verify_complete_opening").entered();
            verifier.batched_verify_embedded(
                &mut replay,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?
        };
        drop(guard);
        replay.public_message(&BytesMsg(b"application-suffix"));
        let continuation: [u8; 32] = replay.verifier_message();
        if continuation != fixture.continuation {
            return Err("caller transcript continuation mismatch".into());
        }
        pending.check_eof(replay)?;
        Ok(())
    };
    let start = std::time::Instant::now();
    once()?;
    println!("verify_first wall_ns={}", start.elapsed().as_nanos());
    // Repeated verification reuses this process's verifier, after the first
    // run above as warm-up. The span totals then cover the repeats only.
    let repeats = std::env::var("BINARY_SOURCE_VERIFY_REPEAT")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    if repeats > 0 {
        timings.clear();
        let mut walls = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let start = std::time::Instant::now();
            once()?;
            walls.push(start.elapsed().as_nanos());
        }
        walls.sort_unstable();
        println!(
            "verify_repeat count={repeats} median_ns={} min_ns={} max_ns={} rayon_num_threads={}",
            walls[repeats / 2],
            walls[0],
            walls[repeats - 1],
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".into()),
        );
    }
    println!("verification passed=true caller_transcript_continuation_matches=true online_a_reads=forbidden");
    Ok(())
}
